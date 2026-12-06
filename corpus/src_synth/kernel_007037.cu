// task: Compute a particle's potential energy contribution from 1-4 interactions (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos:        [particle positions in double]
// bounds: N <= 256
// launch: <<<N/256, 256>>> or <<<N/128, 128>>> depending on N

extern "C" __global__ void kernel_entry(const double* pos, double* pot, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int id = bid * blockDim.x + tid;

    if (id >= N) return;

    double x = pos[id];
    double p = 0.0;

    for (int i = id; i < N && i - id < 4; ++i) {
        if (i == id) continue;
        double dx = pos[i] - x;
        double r2 = dx * dx;
        p += 1.0 / sqrt(r2);
    }

    pot[id] = p;
}
