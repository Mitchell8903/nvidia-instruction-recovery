// task: Infer ancestry from admixture proportions for multiple individuals.
// injection_type: oob_read

#include <cuda_runtime.h>

#define MAX_INDIVIDUALS 1024
#define MAX_SOURCES 32

__device__ float distance(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(float *admixtureProportions, char *ancestryLabels, int numIndividuals, int numSources) {
    int individual = blockIdx.x * blockDim.x + threadIdx.x;
    if (individual >= numIndividuals) {
        return;
    }

    float minDistance = -1.0f;
    int bestSourceIndex = -1;

    for (int source = 0; source < numSources; ++source) {
        int sourceOffset = individual * numSources + source;
        float distanceToSource = 0.0f;

        for (int sourceIndividual = 0; sourceIndividual <= MAX_INDIVIDUALS; ++sourceIndividual) { // Out-of-bounds READ here
            if (sourceIndividual >= numIndividuals) {
                continue;
            }

            int index = sourceOffset * MAX_INDIVIDUALS + sourceIndividual;
            distanceToSource += distance(admixtureProportions[index], admixtureProportions[sourceIndividual]);
        }

        if (minDistance == -1.0f || distanceToSource < minDistance) {
            minDistance = distanceToSource;
            bestSourceIndex = source;
        }
    }

    ancestryLabels[individual] = static_cast<char>(bestSourceIndex);
}
