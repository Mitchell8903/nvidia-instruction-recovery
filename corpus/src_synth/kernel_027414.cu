// task: JPEG DC coefficient differential encoding for 8x8 blocks (int, across entire image)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input 8x8 block of DC coefficients, dst: output encoded block, strideSrc: pitch of input block, strideDst: pitch of output block
// bounds: src and dst must be valid for 8x8 blocks with the given strides
// launch: gridDim.x = gridDim.y = ceil(Width / 8); blockDim.x = blockDim.y = 8; shared memory not used
extern "C" __global__ void kernel_entry(int* src, int* dst, int strideSrc, int strideDst) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y;

    if (x >= 8 || y >= 8) return;

    int idx = y * strideSrc + x;
    int prevIdx = idx - strideSrc;
    int encoded = src[idx] - src[prevIdx];

    if (threadIdx.x < 4) {
        __syncthreads();
    }

    dst[idx] = encoded;
}
