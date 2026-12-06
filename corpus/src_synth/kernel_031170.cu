// task: Apply a taper (windowing function) to 3D seismic data, single precision
// injection_type: raw_data_race

// args:   data: input 3D seismic data array (float), size: dimensions of the data array, taper_length: length of the taper window in each dimension (int)
// bounds: data is a valid 3D array with dimensions x, y, z where x >= taper_length, y >= taper_length, z >= taper_length
// launch: gridDim.x * blockDim.x should be >= size.x, gridDim.y * blockDim.y should be >= size.y, gridDim.z * blockDim.z should be >= size.z

extern "C" __global__ void kernel_entry(float* data, int size_x, int size_y, int size_z, int taper_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < size_x && idy < size_y && idz < size_z) {
        float taper_x = idx < taper_length ? idx / static_cast<float>(taper_length) : 1.0f - ((idx - (size_x - taper_length)) / static_cast<float>(taper_length));
        float taper_y = idy < taper_length ? idy / static_cast<float>(taper_length) : 1.0f - ((idy - (size_y - taper_length)) / static_cast<float>(taper_length));
        float taper_z = idz < taper_length ? idz / static_cast<float>(taper_length) : 1.0f - ((idz - (size_z - taper_length)) / static_cast<float>(taper_length));

        // Removed __syncthreads() here
        data[idz * size_y * size_x + idy * size_x + idx] *= taper_x * taper_y * taper_z;
    }
}
