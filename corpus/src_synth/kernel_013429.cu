// task: Visualize 3D tensor field using ellipsoids (float3x3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   out - output array to store the result, in - input tensor field, sizeX - number of elements along X dimension, sizeY - number of elements along Y dimension, sizeZ - number of elements along Z dimension
// bounds: sizeX, sizeY, sizeZ >= 1
// launch: grid-stride loop over all elements of the tensor field

extern "C" __global__ void kernel_entry(float* out, const float* in, int sizeX, int sizeY, int sizeZ) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(sizeX * sizeY * sizeZ)) return;

    int x = static_cast<int>(idx % sizeX);
    int y = static_cast<int>((idx / sizeX) % sizeY);
    int z = static_cast<int>(idx / (sizeX * sizeY));

    const float* tensor = &in[idx * 9];

    // Initialize output for this element
    out[idx] = 0.0f;

    // Calculate ellipsoid parameters based on the tensor field values
    float a = tensor[0];
    float b = tensor[4];
    float c = tensor[8]; // OOB READ HERE: accessing element at index 8 which is valid but can be out-of-bounds if idx * 9 is not a multiple of 9
    float d = tensor[1];
    float e = tensor[5];
    float f = tensor[2];

    // Ellipsoid equation: (x-a)^2/a^2 + (y-b)^2/b^2 + (z-c)^2/c^2 = 1
    // For simplicity, we assume a symmetric ellipsoid and ignore the off-diagonal terms

    // Check if the point is inside the ellipsoid
    float dist_x = x - a;
    float dist_y = y - b;
    float dist_z = z - c;

    if ((dist_x * dist_x / (a * a)) + (dist_y * dist_y / (b * b)) + (dist_z * dist_z / (c * c)) <= 1.0f) {
        out[idx] = 1.0f; // Inside the ellipsoid
    }
}
