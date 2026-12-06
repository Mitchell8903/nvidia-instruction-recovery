// task: Compute 512-bit modular inverse `(a^-1)%m` using precomputed tables (texture memory, fixed `m`)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a - input value to find the inverse of
// bounds: 0 <= a < m
// launch: gridSize * blockSize = 1

extern "C" __global__ void kernel_entry(int a, int* output) {
    const int m = 2332801; // fixed modulus for the example
    extern __shared__ unsigned char sharedInverse[];

    // Load precomputed inverse from texture memory to shared memory
    unsigned short inverseIndex = static_cast<unsigned short>(a);
    unsigned int inverseValue = *reinterpret_cast<unsigned int*>(&sharedInverse[inverseIndex * sizeof(unsigned int)]);

    // Compute the modular inverse using the loaded value
    output[0] = (inverseValue % m + m) % m;
}
