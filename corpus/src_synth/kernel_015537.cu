// task: Apply 3D `double` implicit vertical diffusion with local matrix inversion.
// injection_type: raw_data_race

// args:   data: 3D array of double values to be diffused, size: dimensions of the data array, dt: time step, diff_coeff: diffusion coefficient, inv_matrix: 2x2 matrix for local inversion
// bounds: size must be at least 2 in each dimension
// launch: grid and block sizes must match

extern "C" __global__ void kernel_entry(double* data, int* size, double dt, double diff_coeff, double* inv_matrix) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 1 || x >= size[0] - 1 || y < 1 || y >= size[1] - 1 || z < 1 || z >= size[2] - 1) {
        return;
    }

    const long long index = static_cast<long long>(z * size[1] + y) * size[0] + x;

    double laplacian = (data[index - size[0]] + data[index + size[0]] +
                        data[index - 1]   + data[index + 1] -
                        4.0 * data[index]) / (dt * diff_coeff);

    double new_value = data[index] + laplacian;

    // Local matrix inversion
    __syncthreads(); // Missing synchronization barrier here
    double det = inv_matrix[0] * inv_matrix[3] - inv_matrix[1] * inv_matrix[2];
    if (det == 0.0) {
        return; // Singular matrix, no valid solution
    }

    double inv_det = 1.0 / det;
    double a = inv_matrix[3] * inv_det;
    double b = -inv_matrix[1] * inv_det;
    double c = -inv_matrix[2] * inv_det;
    double d = inv_matrix[0] * inv_det;

    new_value = a * data[index - size[0]] + b * data[index + size[0]] +
                c * data[index - 1]   + d * data[index + 1];

    data[index] = new_value;
}
