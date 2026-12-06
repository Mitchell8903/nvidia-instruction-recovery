// task: Batched elliptic curve point deserialization for SIKE.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dev_points: input points in serialized format (x0, y0, x1, y1, ...)
//         dev_out: output points in decompressed format (x0, y0, z0, x1, y1, z1, ...)
// bounds: gridDim.x * blockDim.x must be >= number of points
// launch: one block per point

__device__ void deserialize_point(char* point, char* out) {
    // Assuming each point is 4 bytes for simplicity
    int x0 = *(int*)point;
    int y0 = *(int*)(point + 4);
    int z0 = 1; // Simplified assumption for z0

    *(int*)out = x0;
    *(int*)(out + 4) = y0;
    *(int*)(out + 8) = z0;
}

extern "C" __global__ void kernel_entry(char* dev_points, char* dev_out, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Remove the bounds check to introduce out-of-bounds write
    deserialize_point(dev_points + idx * 8, dev_out + idx * 12);
}
