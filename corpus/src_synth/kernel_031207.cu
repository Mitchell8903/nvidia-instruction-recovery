// task: Apply 2D Radon transform (parabolic) to common midpoint gather, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_data: input 2D array of size [nx][ny], dest_data: output 1D array of size [np]
// bounds: nx > 0, ny > 0, np > 0
// launch: (np + 31) / 32, 1, 1

__device__ __forceinline__ float parabola_interpolation(float a, float b, float c, float x) {
    return a * x * x + b * x + c;
}

extern "C" __global__ void kernel_entry(float* src_data, float* dest_data, int nx, int ny, int np) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= np) return;

    // Calculate angles for parabolic Radon transform
    float angle = 2.0f * M_PI * idx / np - M_PI_2;
    float sin_theta = sin(angle);
    float cos_theta = cos(angle);

    // Initialize sum and count
    float sum = 0.0f;
    int count = 0;

    // Grid-stride loop over the input data
    for (long long ix = 0; ix < nx; ix += blockDim.x * gridDim.x) {
        for (long long iy = 0; iy < ny; iy += blockDim.y * gridDim.y) {
            long long src_idx = ix + iy * nx;
            float x = ix - nx / 2.0f;
            float y = iy - ny / 2.0f;

            // Apply parabolic transform
            float r = sqrt(x * x + y * y);
            float t = atan2(y, x);
            float s = r * sin_theta + t * cos_theta;
            float c = r * cos_theta - t * sin_theta;

            if (s >= 0 && s < nx) {
                sum += src_data[src_idx]; // Out-of-bounds read here
                count++;
            }
        }
    }

    // Interpolate and store the result
    if (count > 0) {
        dest_data[idx] = sum / count;
    } else {
        dest_data[idx] = 0.0f;
    }
}
