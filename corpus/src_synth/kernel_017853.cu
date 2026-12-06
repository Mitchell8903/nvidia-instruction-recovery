// task: Generate 2D environment from noisy depth map using median filter (ushort, shared memory).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input depth map (ushort*), output: pointer to output depth map (ushort*), width: width of the image (int), height: height of the image (int)
// bounds: width and height must be positive, input and output pointers must not be null
// launch: grid stride loop with dynamic shared memory allocation

__device__ ushort median(ushort* values, int size) {
    if (size <= 0) return 0;
    __shared__ ushort sh_values[9];
    int idx = threadIdx.x + threadIdx.y * blockDim.x;
    if (idx < size) {
        sh_values[idx] = values[idx];
    }
    __syncthreads();

    if (size == 1) return sh_values[0];
    for (int s = size / 2; s > 0; s /= 2) {
        if (threadIdx.x < s && idx + s < size) {
            if (sh_values[idx] > sh_values[idx + s]) {
                ushort temp = sh_values[idx];
                sh_values[idx] = sh_values[idx + s];
                sh_values[idx + s] = temp;
            }
        }
        __syncthreads();
    }
    return sh_values[size / 2];
}

extern "C" __global__ void kernel_entry(ushort* input, ushort* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        ushort values[9] = {0};
        int idx = 0;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i;
                int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    values[idx++] = input[ny * width + nx];
                }
            }
        }

        if (threadIdx.x == 0) { __syncthreads(); } // Divergent barrier
        output[y * width + x] = median(values, idx);
    }
}
