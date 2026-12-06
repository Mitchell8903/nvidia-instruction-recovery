// task: 2D Simpson's 1/3 Rule for double cosine product (cos(x)*cos(y)) on a grid with shared memory reduction with vector loads
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x_min, x_max, y_min, y_max, nx, ny, shared_size
// bounds: 0 <= x_min < x_max, 0 <= y_min < y_max, nx > 1, ny > 1, shared_size >= (nx/2) * (ny/2)
// launch: gridDim.x * blockDim.x == (nx / 2), gridDim.y * blockDim.y == (ny / 2)

__device__ double simpsons_rule(double x_min, double dx, double y_min, double dy, double *data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    double sum = data[idx] * data[idy];
    if (idx > 0 && idy > 0) {
        if (idx < gridDim.x * blockDim.x - 1 && idy < gridDim.y * blockDim.y - 1) {
            sum += 4 * data[idx + 1] * data[idy + 1]; // OOB WRITE HERE
            sum += 2 * (data[idx] * data[idy + 1] + data[idx + 1] * data[idy]);
        } else if (idx < gridDim.x * blockDim.x - 1) {
            sum += 4 * data[idx + 1] * data[idy];
        } else if (idy < gridDim.y * blockDim.y - 1) {
            sum += 4 * data[idx] * data[idy + 1];
        }
    }

    __shared__ double shared_data[256]; // Adjust size based on shared_size
    shared_data[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    return shared_data[0] * dx * dy / 9.0;
}

extern "C" __global__ void kernel_entry(double x_min, double x_max, double y_min, double y_max, int nx, int ny, char *data_ptr) {
    const long long idx = static_cast<long long>(threadIdx.x + blockIdx.x * blockDim.x);
    const long long idy = static_cast<long long>(threadIdx.y + blockIdx.y * blockDim.y);

    if (idx < nx && idy < ny) {
        double x = x_min + idx * (x_max - x_min) / (nx - 1);
        double y = y_min + idy * (y_max - y_min) / (ny - 1);
        data_ptr[idx * ny + idy] = static_cast<char>(cos(x) * cos(y));
    }
}
