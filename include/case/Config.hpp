#ifndef MFLOW_CONFIG_HPP
#define MFLOW_CONFIG_HPP

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

/**
 * @brief A case dictionary
 */
class Config
{

public:
    /**
     * @brief Loads the dictionary named on the command line
     */
    Config(int argc, char **argv)
    {
        caseRoot_ = ".";
        std::string dictPath = "case.dict";

        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];

            if (argument == "-dict" && i + 1 < argc) {
                dictPath = argv[++i];
                caseRoot_ = std::filesystem::path(dictPath).parent_path();
                if (caseRoot_.empty()) caseRoot_ = ".";
            } else if (argument.starts_with("-")) {
                flags_.push_back(argument);
            }
        }

        load(dictPath);
    }


    /**
     * @brief Reads a required key
     */
    template<class T>
    [[nodiscard]] T get(const std::string &key) const
    {
        const auto it = values_.find(key);
        if (it == values_.end())
            throw std::runtime_error("Config: missing key '" + key + "'");

        std::istringstream in(it->second);
        T value{};
        if (!(in >> value))
            throw std::runtime_error("Config: cannot parse key '" + key + "' from value '" +
                                     it->second + "'");
        return value;
    }


    /**
     * @brief Reads an optional key
     */
    template<class T>
    [[nodiscard]] T getOr(const std::string &key, T fallback) const
    {
        return values_.contains(key) ? get<T>(key) : fallback;
    }


    /**
     * @brief Lists the blocks declared directly inside a block
     */
    [[nodiscard]] const std::vector<std::string> &blocks(const std::string &prefix) const
    {
        static const std::vector<std::string> none;
        const auto it = blocks_.find(prefix);
        return it == blocks_.end() ? none : it->second;
    }

    /**
     * @brief Lists the entries declared directly inside a block
     */
    [[nodiscard]] const std::vector<std::string> &keys(const std::string &prefix) const
    {
        static const std::vector<std::string> none;
        const auto it = keys_.find(prefix);
        return it == keys_.end() ? none : it->second;
    }

    /**
     * @brief Tests for a bare command-line switch
     */
    [[nodiscard]] bool flag(const std::string &name) const
    {
        return std::find(flags_.begin(), flags_.end(), name) != flags_.end();
    }

    /** @returns The directory holding the dictionary, which paths in it are relative to */
    [[nodiscard]] std::filesystem::path caseRoot() const { return caseRoot_; }

    /** @returns The directory the field snapshots are written into */
    [[nodiscard]] std::filesystem::path outputDir() const { return caseRoot_ / "output"; }

    /** @returns The directory the global quantity tables are written into */
    [[nodiscard]] std::filesystem::path quantitiesDir() const { return caseRoot_ / "globalQuantities"; }

    /** @returns The directory the per-point time series are written into */
    [[nodiscard]] std::filesystem::path probesDir() const { return caseRoot_ / "probes"; }

private:
    std::filesystem::path caseRoot_;
    std::unordered_map<std::string, std::string> values_;
    std::unordered_map<std::string, std::vector<std::string>> blocks_;
    std::unordered_map<std::string, std::vector<std::string>> keys_;
    std::vector<std::string> flags_;

    /**
     * @brief Splits the dictionary into words
     */
    static std::vector<std::string> tokenize(const std::string &path)
    {
        std::ifstream file(path);
        if (!file)
            throw std::runtime_error("Config: cannot open dictionary '" + path +
                                     "'. Expected case.dict in the working directory, "
                                     "or pass -dict <path>.");

        std::vector<std::string> tokens;
        std::string line;
        while (std::getline(file, line)) {
            if (const auto comment = line.find("//"); comment != std::string::npos)
                line = line.substr(0, comment);

            std::string word;
            for (const char ch : line) {
                if (ch == '{' || ch == '}' || ch == ';') {
                    if (!word.empty()) { tokens.push_back(word); word.clear(); }
                    tokens.emplace_back(1, ch);
                } else if (std::isspace(static_cast<unsigned char>(ch))) {
                    if (!word.empty()) { tokens.push_back(word); word.clear(); }
                } else {
                    word += ch;
                }
            }
            if (!word.empty()) tokens.push_back(word);
        }
        return tokens;
    }


    /**
     * @brief Parses the dictionary into the key-value map
     *
     * @param path the dictionary to read
     * @throws std::runtime_error on an unnamed block, an unmatched brace, or
     *         an entry outside any block that never reaches a semicolon
     */
    void load(const std::string &path)
    {
        std::vector<std::string> prefix;
        std::vector<std::string> pending;

        const auto join = [](const std::vector<std::string> &parts) {
            std::string out;
            for (const auto &p : parts) {
                if (!out.empty()) out += '.';
                out += p;
            }
            return out;
        };

        for (const auto &token : tokenize(path)) {
            if (token == "{") {
                if (pending.empty())
                    throw std::runtime_error("Config: '{' without a block name in '" + path + "'");

                const std::string parent = join(prefix);
                blocks_[parent].push_back(pending.back());
                prefix.push_back(pending.back());
                pending.clear();
            } else if (token == "}") {
                if (prefix.empty())
                    throw std::runtime_error("Config: unmatched '}' in '" + path + "'");
                if (!pending.empty())
                    throw std::runtime_error("Config: missing ';' before '}' in '" + path +
                                             "', after '" + pending.front() + "'");
                prefix.pop_back();
            } else if (token == ";") {
                if (pending.empty()) continue;

                std::string value;
                for (size_t i = 1; i < pending.size(); ++i) {
                    if (!value.empty()) value += ' ';
                    value += pending[i];
                }

                std::vector<std::string> full = prefix;
                full.push_back(pending.front());
                if (!value.empty()) {
                    values_[join(full)] = value;
                    keys_[join(prefix)].push_back(pending.front());
                }

                pending.clear();
            } else {
                pending.push_back(token);
            }
        }

        if (!prefix.empty())
            throw std::runtime_error("Config: unclosed '{' for block '" + prefix.back() +
                                     "' in '" + path + "'");
        if (!pending.empty())
            throw std::runtime_error("Config: missing ';' at the end of '" + path +
                                     "', after '" + pending.front() + "'");
    }
};

#endif //MFLOW_CONFIG_HPP
