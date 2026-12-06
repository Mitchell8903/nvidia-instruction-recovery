// task: Search a spectral library using cosine similarity in double precision (double, batched)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   query: input data, library: spectral library, output: similarity scores
// bounds: query length is N, library length is M, each element has D dimensions
// launch: at least one block per dimension, threads per block = min(256, ceil(N/threads))
extern "C" __global__ void kernel_entry(double* query, double* library, double* output, int N, int M, int D) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (int i = 0; i < M; ++i) {
        double dotProduct = 0.0, normQuery = 0.0, normLibrary = 0.0;
        for (int j = 0; j < D; ++j) {
            double qj = query[idx * D + j];
            double lj = library[i * D + j];
            dotProduct += qj * lj;
            normQuery += qj * qj;
            normLibrary += lj * lj;
        }
        if (normQuery == 0.0 || normLibrary == 0.0) {
            output[idx * M + i] = 0.0;
        } else {
            output[idx * M + i] = dotProduct / (sqrt(normQuery) * sqrt(normLibrary));
        }
    }
}
