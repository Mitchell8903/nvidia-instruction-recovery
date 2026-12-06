// task: Apply a general single-qubit rotation gate (U3) (complex<double>, Euler angles)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: double* - array of complex numbers representing the qubits to be rotated
//         theta: double - rotation angle
//         phi: double - first Euler angle
//         lambda: double - second Euler angle
// bounds: input must be a pointer to a valid array of at least size num_qubits * 2 (real and imaginary parts)
// launch: grid-stride loop over qubits; no shared memory used

extern "C" __global__ void kernel_entry(double* input, int num_qubits, double theta, double phi, double lambda) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= num_qubits) {  // Out-of-bounds write vulnerability
        double c_theta = cos(theta / 2);
        double s_theta = sin(theta / 2);
        double c_phi = cos(phi);
        double s_phi = sin(phi);
        double c_lambda = cos(lambda);
        double s_lambda = sin(lambda);

        // Rotation matrix elements
        double U11 = c_theta * c_lambda - s_theta * c_phi * s_lambda;
        double U12 = -c_theta * s_lambda - s_theta * c_phi * c_lambda;
        double U21 = s_theta * c_lambda + c_theta * c_phi * s_lambda;
        double U22 = -s_theta * s_lambda + c_theta * c_phi * c_lambda;

        // Qubit state
        double q0_real = input[idx * 2];
        double q0_imag = input[idx * 2 + 1];

        // Apply rotation gate
        double result_real = U11 * q0_real - U12 * q0_imag;
        double result_imag = U21 * q0_real - U22 * q0_imag;

        // Store result back to memory
        input[idx * 2] = result_real;
        input[idx * 2 + 1] = result_imag;
    }
}
