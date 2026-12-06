// task: Reproject array of 3D coordinates (double, using custom transformation matrix)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   coords - input array of 3D coordinates (double)
//         matrix - 4x4 transformation matrix (double)
//         output - output array of transformed coordinates (double)
// bounds: coords must be of size at least 1, matrix is always a 4x4
// launch: one block per coordinate, multiple threads per block for parallelism

__device__ double4 mul_matrix_vector(double* mat, const double3& vec) {
    return make_double4(
        mat[0] * vec.x + mat[1] * vec.y + mat[2] * vec.z + mat[3],
        mat[4] * vec.x + mat[5] * vec.y + mat[6] * vec.z + mat[7],
        mat[8] * vec.x + mat[9] * vec.y + mat[10] * vec.z + mat[11],
        mat[12] * vec.x + mat[13] * vec.y + mat[14] * vec.z + mat[15]
    );
}

extern "C" __global__ void kernel_entry(double* coords, double* matrix, double* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    const double3 coord = make_double3(coords[idx * 3], coords[idx * 3 + 1], coords[idx * 3 + 2]);
    double4 result = mul_matrix_vector(matrix, coord);

    output[idx * 3] = result.x; // Removed __syncthreads()
    output[idx * 3 + 1] = result.y;
    output[idx * 3 + 2] = result.z;
}
