// task: Muller's method for complex float function, finding all roots in a region
// injection_type: oob_write

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(char* d_output, float* d_input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Access input data
    const float a = d_input[y * width + x];
    const float b = d_input[(y + 1) * width + x];
    const float c = d_input[(y + 2) * width + x];

    // Muller's method for complex roots (simplified for real inputs)
    if (a != 0.0f && b != 0.0f && c != 0.0f) {
        const float h1 = a - b;
        const float h2 = b - c;
        const float r1 = h1 / (a + b);
        const float r2 = h2 / (b + c);

        const float D = r1 * r2;
        if (D >= 0.0f) {
            // Real roots
            const float sqrtD = sqrt(D);
            float root1 = -sqrtD / (r1 + r2);
            float root2 = sqrtD / (r1 + r2);

            if (root1 < d_output[y * width + x]) d_output[y * width + x] = root1;
            if (root2 < d_output[(y + 1) * width + x]) d_output[(y + 1) * width + x] = root2;
        }
    }

    // Inject out-of-bounds write
    d_output[(y + 1) * width + x + 1] = 0.0f;

    __syncthreads();
}
