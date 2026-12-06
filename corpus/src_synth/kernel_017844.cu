// task: Generate a local 2D cost map from a sparse LIDAR point cloud (float, splatting).
// injection_type: war_data_race

// args:   points - float pointer to sparse LIDAR points; num_points - number of points; resolution - grid resolution as an int tuple; output - float pointer to output cost map
// bounds: points are in [0, 1] range; output is initialized to zero
// launch: dynamic launch with varying block sizes and grids

extern "C" __global__ void kernel_entry(float* points, int num_points, int3 resolution, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = points[idx * 3];
    float y = points[idx * 3 + 1];
    float z = points[idx * 3 + 2];

    // Convert from [0, 1] to grid indices
    int ix = __float2int_rn(x * resolution.x);
    int iy = __float2int_rn(y * resolution.y);
    int iz = __float2int_rn(z * resolution.z);

    // Bounds check
    if (ix < 0 || ix >= resolution.x || iy < 0 || iy >= resolution.y || iz < 0 || iz >= resolution.z) return;

    // Atomic add to output cost map
    atomicAdd(&output[iz * resolution.y * resolution.x + iy * resolution.x + ix], z);

    // Remove the synchronization barrier here to introduce a WAR race
}
