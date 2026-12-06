// task: Translate 3D volume data (nearest-neighbor) (float)
// injection_type: waw_data_race

// args:   output_volume [output float*], input_volume [input const float*], volume_size [const dim3], input_idx [input int*]
// bounds: volume_size.x, volume_size.y, volume_size.z are positive integers
// launch: gridDim.x * blockDim.x >= volume_size.x, gridDim.y * blockDim.y >= volume_size.y, gridDim.z * blockDim.z >= volume_size.z

extern "C" __global__ void kernel_entry(float* output_volume, const float* input_volume, dim3 volume_size, int* input_idx) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= volume_size.x || y >= volume_size.y || z >= volume_size.z) return;

    int idx = x + y * volume_size.x + z * volume_size.x * volume_size.y;
    output_volume[idx] = input_volume[input_idx[idx]]; // Removed the atomicAdd to introduce WAW race
}
