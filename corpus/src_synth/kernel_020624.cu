// task: Store a smaller dense Fock matrix in shared memory for faster iterative diagonalization, float.
// injection_type: divergent_thread

// args:   fockMatrix: Pointer to the dense Fock matrix in global memory
// bounds: fockMatrix is a square matrix with dimensions N x N, where N is a multiple of blockDim.x
// launch: Grid size must be 1, Block size must be (N, 1)
extern "C" __global__ void kernel_entry(float* fockMatrix) {
    const int N = blockDim.x;
    extern __shared__ float sharedFock[];

    // Calculate global index in the matrix
    const int idxGlobal = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for global index
    if (idxGlobal < N * N) {
        // Calculate row and column indices
        const int row = idxGlobal / N;
        const int col = idxGlobal % N;

        // Bounds check for matrix access
        if (row < N && col < N) {
            // Store the Fock matrix element in shared memory
            sharedFock[threadIdx.x] = fockMatrix[idxGlobal];
        }
    }

    __syncthreads();

    // Broadcast shared memory to global memory (optional, depends on usage)
    if (threadIdx.x < N) {  // Introduce divergence here
        const int idxShared = threadIdx.x;
        fockMatrix[idxGlobal] = sharedFock[idxShared];
    }
}
