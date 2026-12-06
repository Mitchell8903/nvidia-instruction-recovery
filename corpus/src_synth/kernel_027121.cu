// task: Extract `int8` watermark from `int` image blocks using inverse SVD.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img: input image blocks, watermark: output watermark, block_size: size of each block
// bounds: img is padded to be multiple of block_size in both dimensions
// launch: gridDim.x * blockDim.x must equal the number of blocks in the image

extern "C" __global__ void kernel_entry(int8_t* img, int* watermark, int block_size) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    int i = by * blockDim.y + ty;
    int j = bx * blockDim.x + tx;

    if (i <= block_size && j <= block_size) { // Remove bounds guard
        __shared__ float S[16];
        __shared__ float U[256];
        __shared__ float Vt[256];

        // Load data into shared memory
        int8_t img_val = img[(by * blockDim.y + ty) * block_size + (bx * blockDim.x + tx)];
        float img_f = static_cast<float>(img_val);

        U[i * block_size + j] = 0.0f;
        Vt[j * block_size + i] = 0.0f;

        __syncthreads();

        // Perform SVD on the shared data
        // (This is a simplified version for demonstration purposes)
        if (i == 0 && j == 0) {
            S[0] = img_f;
        }
        __syncthreads();

        // Extract watermark from the singular value
        int8_t watermark_val = static_cast<int8_t>(S[0]);
        watermark[(by * blockDim.y + ty) * block_size + (bx * blockDim.x + tx)] = watermark_val;
    }
}
