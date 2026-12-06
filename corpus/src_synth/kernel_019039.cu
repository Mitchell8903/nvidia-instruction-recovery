// task: Compute forward warped image (float, I1_warped(x,y) = I1(x-u,y-v))
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   I1: input image, u: x displacement, v: y displacement, I1_warped: output warped image
// bounds: I1 and I1_warped are 2D images with dimensions width x height
// launch: grid-stride loop over the entire image

extern "C" __global__ void kernel_entry(float* I1, float* u, float* v, float* I1_warped, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width * height)) {
        int x = static_cast<int>(idx % width);
        int y = static_cast<int>(idx / width);

        float u_val = __ldca(&u[y * width + x]);
        float v_val = __ldca(&v[y * width + x]);

        int x_warped = static_cast<int>(x - u_val);
        int y_warped = static_cast<int>(y - v_val);

        if (x_warped >= 0 && x_warped < width && y_warped >= 0 && y_warped < height) {
            I1_warped[idx] = __ldca(&I1[y_warped * width + x_warped]);
        } else {
            I1_warped[idx] = 0.0f; // Assuming black pixels outside image bounds
        }
    }
}
