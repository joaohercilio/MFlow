#ifndef MFLOW_VTKWRITER_HPP
#define MFLOW_VTKWRITER_HPP

#include "case/Geometry.hpp"
#include "core/Index.hpp"
#include "lbm/Moments.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

enum class VtiField { Rho, U, NodeKind, StrainRate };


/**
 * @brief One field that saveVTI can write
 *
 * Every entry is derivable from the ten moments stored at a node, so adding one
 * is an entry here plus a case in fill().
 */
struct VtiFieldInfo
{
    const char *name;
    VtiField id;
    int components;
    const char *type;
};


inline const VtiFieldInfo VTI_FIELDS[] = {
    {"rho",        VtiField::Rho,        1, "Float32"},
    {"u",          VtiField::U,          3, "Float32"},
    {"nodeKind",   VtiField::NodeKind,   1, "UInt8"},
    {"strainRate", VtiField::StrainRate, 1, "Float32"},
};


class VtkWriter
{
public:

    explicit VtkWriter(std::filesystem::path directory) : directory_(std::move(directory))
    {
        std::filesystem::create_directories(directory_);
    }

    void write(int step, const std::vector<dfloat> &mom, const uint8_t *faceKind,
               const std::vector<VtiField> &fields) const
    {
        char name[64];
        std::snprintf(name, sizeof(name), "step_%06d.vti", step);
        const auto path = directory_ / name;

        std::ofstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("VtkWriter: cannot open '" + path.string() + "'");

        const size_t nodes = NODE_COUNT;

        file << "<?xml version=\"1.0\"?>\n"
             << "<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" "
             << "header_type=\"UInt64\">\n"
             << "  <ImageData WholeExtent=\"0 " << NX - 1 << " 0 " << NY - 1 << " 0 " << NZ - 1
             << "\" Origin=\"0 0 0\" Spacing=\"1 1 1\">\n"
             << "    <Piece Extent=\"0 " << NX - 1 << " 0 " << NY - 1 << " 0 " << NZ - 1 << "\">\n"
             << "      <PointData>\n";

        uint64_t offset = 0;
        for (const VtiField id : fields) {
            const VtiFieldInfo &info = describe(id);
            const uint64_t bytes = nodes * info.components * width(info);

            file << "        <DataArray type=\"" << info.type << "\" Name=\"" << info.name
                 << "\" NumberOfComponents=\"" << info.components
                 << "\" format=\"appended\" offset=\"" << offset << "\"/>\n";
            offset += sizeof(uint64_t) + bytes;
        }

        file << "      </PointData>\n    </Piece>\n  </ImageData>\n"
             << "  <AppendedData encoding=\"raw\">\n   _";

        std::vector<float> reals(3 * nodes);
        std::vector<uint8_t> bytes(nodes);

        for (const VtiField id : fields) {
            const VtiFieldInfo &info = describe(id);
            const uint64_t size = nodes * info.components * width(info);

            fill(id, mom, faceKind, reals, bytes);

            const void *data = info.id == VtiField::NodeKind
                                   ? static_cast<const void *>(bytes.data())
                                   : static_cast<const void *>(reals.data());

            file.write(reinterpret_cast<const char *>(&size), sizeof(size));
            file.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
        }

        file << "\n  </AppendedData>\n</VTKFile>\n";
    }

private:
    static const VtiFieldInfo &describe(VtiField id)
    {
        for (const VtiFieldInfo &info : VTI_FIELDS)
            if (info.id == id) return info;
        return VTI_FIELDS[0];
    }

    static size_t width(const VtiFieldInfo &info)
    {
        return info.id == VtiField::NodeKind ? sizeof(uint8_t) : sizeof(float);
    }

    static void fill(VtiField id, const std::vector<dfloat> &mom, const uint8_t *faceKind,
                     std::vector<float> &reals, std::vector<uint8_t> &bytes)
    {
        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y)
                for (int x = 0; x < NX; ++x) {
                    const size_t node = (static_cast<size_t>(z) * NY + y) * NX + x;

                    switch (id) {
                        case VtiField::Rho:
                            reals[node] = static_cast<float>(
                                RHO_0 + mom[idxMomGlobal(x, y, z, M_RHO_INDEX)]);
                            break;

                        case VtiField::U:
                            for (int d = 0; d < 3; ++d)
                                reals[3 * node + d] = static_cast<float>(
                                    mom[idxMomGlobal(x, y, z, M_UX_INDEX + d)] / SCALE_U);
                            break;

                        case VtiField::NodeKind: {
                            const int face = faceAt(x, y, z, faceKind);
                            bytes[node] = face < 0 ? NODE_FLUID : faceKind[face];
                            break;
                        }

                        case VtiField::StrainRate:
                            reals[node] = static_cast<float>(strainMagnitude(mom, x, y, z));
                            break;
                    }
                }
    }

    /** |S| = sqrt(2 S_ab S_ab), the off-diagonal pairs counted twice */
    static double strainMagnitude(const std::vector<dfloat> &mom, int x, int y, int z)
    {
        dfloat m[NUM_MOMENTS];
        for (int k = 0; k < NUM_MOMENTS; ++k) m[k] = mom[idxMomGlobal(x, y, z, k)];

        double s[6];
        strainRate(m, s);

        return std::sqrt(2.0 * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]
                              + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])));
    }

    std::filesystem::path directory_;
};

#endif
