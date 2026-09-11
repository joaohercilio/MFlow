#ifndef MFLOW_QUANTITYFILE_HPP
#define MFLOW_QUANTITYFILE_HPP

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>


/**
 * @brief One table of rows keyed by step, appended to on a restart
 *
 * On a resume the rows past the checkpoint step are dropped first, so the
 * table never carries steps that were run twice.
 */
class QuantityFile
{
public:
    void open(const std::filesystem::path &directory, const std::string &name,
              int resumeStep = -1)
    {
        std::filesystem::create_directories(directory);

        const auto path = directory / (name + ".dat");

        if (resumeStep >= 0) trim(path, resumeStep);

        out_.open(path, resumeStep >= 0 ? std::ios::app : std::ios::trunc);
        if (!out_) throw std::runtime_error("QuantityFile: cannot open '" + path.string() + "'");
    }

    /** @returns True when the file was opened */
    [[nodiscard]] bool isOpen() const { return out_.is_open(); }

    /** @returns True when the file has no rows yet and still wants its header */
    [[nodiscard]] bool needsHeader() { return out_.is_open() && out_.tellp() == 0; }

    /** @returns The stream, for writing the header and the rows */
    std::ofstream &stream() { return out_; }

    std::ofstream &row(int step)
    {
        out_ << step << std::scientific << std::setprecision(10);
        return out_;
    }

    void endRow()
    {
        out_ << std::defaultfloat << "\n";
        out_.flush();
    }

private:
    static void trim(const std::filesystem::path &path, int resumeStep)
    {
        std::ifstream in(path);
        if (!in) return;

        std::string kept;
        std::string line;

        while (std::getline(in, line)) {
            if (!line.empty() && line[0] != '#') {
                int step = 0;
                std::istringstream row(line);
                if (!(row >> step) || step > resumeStep) continue;
            }

            kept += line;
            kept += '\n';
        }
        in.close();

        std::ofstream out(path, std::ios::trunc);
        out << kept;
    }

    std::ofstream out_;
};

#endif //MFLOW_QUANTITYFILE_HPP
