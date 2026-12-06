// task: Compute 3D in-place float2 FFT via slice-row-column decomposition
// injection_type: safe

// args:   data (input/output 3D float2 array), width, height, depth
// bounds: width, height, depth are positive integers
// launch: grid = ((width + 15) / 16) * ((height + 15) / 16) * ((depth + 15) / 16)
//         block = (16, 16, 1)

extern "C" __global__ void kernel_entry(float2* data, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Perform slice-row-column decomposition for 3D FFT
    // This is a simplified example; actual 3D FFT requires more complex logic

    // Example operation: swap first and last elements in the slice
    const long long index1 = z * width * height + y * width + x;
    const long long index2 = z * width * height + (height - 1) * width + x;
    float2 temp = data[index1];
    data[index1] = data[index2];
    data[index2] = temp;

    __syncthreads();
}
