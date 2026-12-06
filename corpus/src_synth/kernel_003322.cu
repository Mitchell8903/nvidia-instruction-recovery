// task: Store photon data (position, direction, power) into global buffer (float4)
// injection_type: war_data_race

#include <cuda_runtime.h>

struct Photon {
    float3 position;
    float3 direction;
    float power;
};

extern "C" __global__ void kernel_entry(Photon* photons, float4* output, int numPhotons) {
    long long photonIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (photonIndex >= static_cast<long long>(numPhotons)) return;

    Photon photon = photons[photonIndex];
    float3 position = photon.position;
    float3 direction = photon.direction;
    float power = photon.power;

    // Example operation: store the data as a float4
    output[photonIndex] = make_float4(position.x, position.y, position.z, power);
}
