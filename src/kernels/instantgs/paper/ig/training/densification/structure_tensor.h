#pragma once
#include "PaperBuffer.h"
#include "scene.h"
#include <memory>
#include <unordered_map>

namespace instantgs {

struct StructureCameraGroups {
	struct ImageStack {
		igbuf::Tensor images;
		std::vector<int64_t> image_indices;
		std::vector<size_t> cameras;
		std::vector<igbuf::Tensor> masks; // of each camera, or empty tensors
		igbuf::Tensor output;
	};
	std::vector<ImageStack> image_stacks;
};

StructureCameraGroups groupStructureCameras(const std::vector<CameraDraw>& draws,
	const std::vector<Camera>& cameras, const IterationSettingsTable& settings);
using StructureTensorCache = std::unordered_map<size_t, igbuf::Tensor>;
StructureTensorCache computeStructureTensors(const StructureCameraGroups& groups);

struct StructurePlans;
// The same map for one [3,H,W] image at a time, zero where a mask ignores it.
class StructureTensors {
public:
	igbuf::Tensor compute(const igbuf::Tensor& image, const igbuf::Tensor& mask);

private:
	std::shared_ptr<StructurePlans> plans;
};

}
