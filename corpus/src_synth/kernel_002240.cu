// task: Compute 3D R2C float FFT via slice-row-column with planar output
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: pointer to input data (float*), size: size of the input (int)
// bounds: size must be a power of 2 for simplicity
// launch: block_size must divide size

extern "C" __global__ void kernel_entry(float* input_data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Compute slice, row, column indices
    int slice = idx / (size * size);
    int row = (idx / size) % size;
    int col = idx % size;

    // Perform R2C FFT for the current element
    float real = input_data[idx];
    float imag = 0.0f; // Assuming no imaginary part in input

    __shared__ float shared_real[256];
    __shared__ float shared_imag[256];

    shared_real[threadIdx.x] = real;
    shared_imag[threadIdx.x] = imag;

    __syncthreads();

    for (int s = 1; s < size; s <<= 1) {
        int j = idx ^ s;
        if (j > idx) {
            float tr = shared_real[j];
            float ti = shared_imag[j];

            real = shared_real[idx] - tr * __cosf(s / static_cast<float>(size)) - ti * __sinf(s / static_cast<float>(size));
            imag = shared_imag[idx] + tr * __sinf(s / static_cast<float>(size)) - ti * __cosf(s / static_cast<float>(size));

            shared_real[j] = tr;
            shared_imag[j] = ti;
        }

        __syncthreads();
    }

    input_data[idx] = real; // Output the transformed data
}
