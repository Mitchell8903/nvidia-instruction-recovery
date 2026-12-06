// task: Zero-initialize a 3D grid for density accumulation (float, global memory)
// injection_type: safe

// args:   output_ptr: pointer to 3D grid for density accumulation, x_size: size of the grid in X dimension, y_size: size of the grid in Y dimension, z_size: size of the grid in Z dimension
// bounds: output_ptr points to a valid 3D array of floats, x_size > 0, y_size > 0, z_size > 0
// launch: one block per element in the grid

extern "C" __global__ void kernel_entry(float* output_ptr, int x_size, int y_size, int z_size) {
    long long global_index = (blockIdx.z * y_size + blockIdx.y) * x_size + threadIdx.x;
    
    if (global_index < (long long)x_size * y_size * z_size) {
        output_ptr[global_index] = 0.0f;
    }
}
