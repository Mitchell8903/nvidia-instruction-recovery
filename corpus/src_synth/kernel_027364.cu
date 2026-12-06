// task: Calculate 8x8 Sum of Squared Differences (SSD) for intra block matching (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   ref (reference image), mov (moving image), out (output SSD)
// bounds: ref and mov are 8x8 images, out is a single float
// launch: 1 block of 64 threads
extern "C" __global__ void kernel_entry(const float* ref, const float* mov, float* out) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Bounds check for reference and moving images
    if (tx >= 8 || ty >= 8) return;

    // Load data into shared memory
    __shared__ float ref_sh[64];
    __shared__ float mov_sh[64];

    int idx_ref = ty * 8 + tx;
    int idx_mov = ty * 8 + tx;

    ref_sh[idx_ref] = ref[idx_ref];
    mov_sh[idx_mov] = mov[idx_mov];
    __syncthreads();

    // Calculate SSD in shared memory
    float ssd = 0.0f;
    for (int i = 0; i < 64; ++i) {
        float diff = ref_sh[i] - mov_sh[i];
        ssd += diff * diff;
    }

    // Write result to output
    if (tx == 0 && ty == 0) out[0] = ssd;
}
