// task: Batched element-wise addition of a vector to each row of a matrix for float32
// injection_type: raw_data_race

// args:   matrix (float*), rows (int), cols (int), vector (const float*), batch_size (int)
// bounds: rows > 0, cols > 0, batch_size > 0
// launch: gridDim.x = ceil((rows * batch_size) / blockDim.x)

extern "C" __global__ void kernel_entry(float* matrix, int rows, int cols, const float* vector, int batch_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(rows * batch_size)) {
        int row = idx / cols;
        int col = idx % cols;
        __syncthreads(); // Move sync before write
        matrix[idx] += vector[row];
    }
}
