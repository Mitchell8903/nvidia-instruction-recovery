// task: Inverse Quadratic Interpolation for float, robust against collinear initial points
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x0, x1, x2 - initial points, f0, f1, f2 - function values at initial points
// bounds: x0 < x1 < x2 and all float inputs are valid
// launch: grid-stride loop with shared memory for temporary storage

extern "C" __global__ void kernel_entry(float *x0, float *x1, float *x2, float *f0, float *f1, float *f2, float *result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 1) { // Only one thread per block
        __shared__ float s_x[3], s_f[3];
        
        // Load data into shared memory
        s_x[0] = x0[idx]; s_x[1] = x1[idx]; s_x[2] = x2[idx];
        s_f[0] = f0[idx]; s_f[1] = f1[idx]; s_f[2] = f2[idx];

        // Race condition: Missing __syncthreads() before read
        float a, b, c;
        if ((s_x[1] - s_x[0]) * (s_f[2] - s_f[0]) != (s_x[2] - s_x[0]) * (s_f[1] - s_f[0])) {
            a = s_x[2]*s_f[1] - s_x[1]*s_f[2];
            b = s_x[0]*(s_f[2]-s_f[1]) + s_x[1]*(s_f[0]-s_f[2]) + s_x[2]*(s_f[1]-s_f[0]);
            c = s_x[0]*s_x[1]*s_f[2] - s_x[0]*s_x[2]*s_f[1] - s_x[1]*s_x[2]*s_f[0];
            *result = (a * s_x[0] * s_x[1] * s_x[2]) / (b*b - 4*a*c);
        } else {
            // Collinear points, use linear interpolation as a fallback
            *result = s_x[0] + ((s_f[0]*s_x[1] + s_f[1]*s_x[0]) / (s_f[1] - s_f[0]));
        }
    }
}
