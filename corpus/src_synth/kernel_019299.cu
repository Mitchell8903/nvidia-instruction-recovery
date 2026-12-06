// task: Generate disparity boundary mask (int16, edge detection)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input disparity map (int16), output: output boundary mask (char), width: image width (int), height: image height (int)
// bounds: 0 <= x < width, 0 <= y < height, 0 <= input[x + y * width] < 32768
// launch: grid stride loop over x and y

__device__ char check_edge(int16_t l, int16_t r) {
    return (l == -1 || r == -1) ? 1 : (abs(l - r) > 5) ? 1 : 0;
}

extern "C" __global__ void kernel_entry(const short* input, char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = x + y * width;
        const int16_t l = (x > 0) ? input[idx - 1] : -1;
        const int16_t r = (x < width - 1) ? input[idx + 1] : -1;

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        output[idx] = check_edge(l, r);
    }
}
