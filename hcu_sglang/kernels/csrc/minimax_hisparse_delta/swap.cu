#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

namespace {
constexpr int threads = 256;
constexpr int blocks_per_row = 4;
constexpr int wave_size = 64;
constexpr int heads = 4;
constexpr int words_per_head = 8;
constexpr int page_size = 128;
constexpr int words_per_page = heads * words_per_head * page_size;

void* mapped_address(const at::Tensor& input) {
    if (input.is_cuda()) return input.data_ptr();
    void* mapped = nullptr;
    TORCH_CHECK(hipHostGetDevicePointer(&mapped, input.data_ptr(), 0) == hipSuccess,
                "Mapped host KV is required");
    return mapped;
}

__global__ void swap_delta_pages(
    const int64_t* src, const int* dst, const int* count, const int* ranges,
    const int* real, const uint4* hk, const uint4* hv, uint4* dk, uint4* dv,
    int width, int64_t host_pages, int64_t device_pages) {
    const int row = blockIdx.x / blocks_per_row;
    if (row >= min(*real, static_cast<int>(gridDim.x) / (heads * blocks_per_row)) * heads)
        return;
    const int wave = (blockIdx.x % blocks_per_row) * (threads / wave_size) + threadIdx.x / wave_size;
    const int lane = threadIdx.x % wave_size;
    const int head = row % heads;
    const int copies = min(count[row], width);
    for (int col = wave; col < copies; col += blocks_per_row * threads / wave_size) {
        const int offset = row * width + col;
        const int64_t source = src[offset];
        const int dest = dst[offset];
        if (source < 0 || source >= host_pages || dest <= 0 || dest >= device_pages) continue;
        const int range = ranges[offset];
        const int lo = range & 255;
        const int hi = range >> 8;
        if (lo >= hi || hi > page_size) continue;
        for (int word = lo * words_per_head + lane; word < hi * words_per_head; word += wave_size) {
            const int within_page = (word / words_per_head * heads + head) * words_per_head
                                  + word % words_per_head;
            const int64_t from = source * words_per_page + within_page;
            const int64_t to = int64_t(dest) * words_per_page + within_page;
            dk[to] = hk[from];
            dv[to] = hv[from];
        }
    }
}
}

void swap_delta(const at::Tensor& src, const at::Tensor& dst, const at::Tensor& count,
                const at::Tensor& ranges, const at::Tensor& real,
                const at::Tensor& hk, const at::Tensor& hv,
                const at::Tensor& dk, const at::Tensor& dv) {
    c10::cuda::CUDAGuard guard(src.device());
    TORCH_CHECK(src.dim() == 2 && src.size(0) % heads == 0 && src.size(1) == 128 &&
                src.scalar_type() == at::kLong, "Expected int64 [B*4,128] source pages");
    TORCH_CHECK(dst.sizes() == src.sizes() && ranges.sizes() == dst.sizes() &&
                count.numel() == src.size(0) && real.numel() == 1, "Unexpected plan sizes");
    for (const auto& op : {dst, count, ranges, real}) {
        TORCH_CHECK(op.scalar_type() == at::kInt && op.device() == src.device() && op.is_contiguous(),
                    "Expected contiguous CUDA int32 plan tensors");
    }
    TORCH_CHECK(src.is_cuda() && src.is_contiguous(), "Expected contiguous CUDA source plan");
    for (const auto& pool : {hk,hv,dk,dv}) {
        TORCH_CHECK(pool.dim() == 3 && pool.size(1) == heads && pool.size(2) == 128 &&
                    pool.element_size() == 1 && pool.is_contiguous(),
                    "Expected contiguous byte [T,4,128] KV");
    }
    TORCH_CHECK(hk.sizes() == hv.sizes() && dk.sizes() == dv.sizes() &&
                dk.device() == src.device() && dv.device() == src.device(), "Unexpected KV placement");
    hipLaunchKernelGGL(swap_delta_pages, dim3(src.size(0) * blocks_per_row), dim3(threads), 0,
        at::cuda::getCurrentCUDAStream(), src.data_ptr<int64_t>(), dst.data_ptr<int>(),
        count.data_ptr<int>(), ranges.data_ptr<int>(), real.data_ptr<int>(),
        static_cast<const uint4*>(mapped_address(hk)), static_cast<const uint4*>(mapped_address(hv)),
        static_cast<uint4*>(dk.data_ptr()), static_cast<uint4*>(dv.data_ptr()),
        src.size(1), hk.size(0) / page_size, dk.size(0) / page_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
