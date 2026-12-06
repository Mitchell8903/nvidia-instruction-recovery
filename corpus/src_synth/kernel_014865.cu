// task: Apply Wilson Dirac operator to a spinor field (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   spinorField: pointer to input and output spinor field, float4[3]
// bounds: gridDim.x * blockDim.x must be at least 1; blockIdx.x * blockDim.x + threadIdx.x must not exceed the number of elements in spinorField
// launch: one block per element with a minimum of one block

extern "C" __global__ void kernel_entry(float4* spinorField) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    float4& spinor = spinorField[index];

    // Apply Wilson Dirac operator: (γ_5 D) ψ
    // Assuming γ_5 is a constant diagonal matrix with elements [0, 1, -1, 0]
    // and D is the difference operator along one dimension

    float4 result;
    result.x = spinor.y * -1.0f; // γ_5 * (D ψ)_x
    result.y = spinor.z;
    result.z = spinor.y + 1; // Out-of-bounds read here, shifting index by +1
    result.w = spinor.x * -1.0f;

    spinorField[index] = result;
}
