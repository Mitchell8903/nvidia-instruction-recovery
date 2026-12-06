// task: Convert Cartesian coordinates to spherical (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x (input float), y (input float), z (input float),
//        r (output float), theta (output float), phi (output float)
// bounds: none
// launch: grid-stride loop with one thread per element

extern "C" __global__ void kernel_entry(float* x, float* y, float* z, float* r, float* theta, float* phi) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    for (; idx < n; idx += blockDim.x * gridDim.x) {
        float x_val = x[idx];
        float y_val = y[idx];
        float z_val = z[idx];

        r[idx] = sqrtf(x_val * x_val + y_val * y_val + z_val * z_val);
        if (r[idx] == 0.0f) {
            theta[idx] = phi[idx] = 0.0f;
        } else {
            // Inject WAW data race by removing the if condition
            theta[idx] = atan2f(y_val, x_val);
            phi[idx] = acosf(z_val / r[idx]);
        }
    }
}
