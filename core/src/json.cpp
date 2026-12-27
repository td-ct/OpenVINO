#include <ovwb/json.hpp>

#include <charconv>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace ovwb {
namespace {

void appendUtf8(std::string& output, std::uint32_t codepoint) {
    if (codepoint <= 0x7F) {
        output.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7FF) {
        output.push_back(static_cast<char>(0xC0 | (codepoint >> 6)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else if (codepoint <= 0xFFFF) {
        output.push_back(static_cast<char>(0xE0 | (codepoint >> 12)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else {
        output.push_back(static_cast<char>(0xF0 | (codepoint >> 18)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    }
}

class Parser {
public:
    explicit Parser(std::string_view text) : text_(text) {}

    Json run() {
        skipWhitespace();
        Json result = parseValue();
        skipWhitespace();
        if (position_ != text_.size()) {
            fail("unexpected trailing content");
        }
        return result;
    }

private:
    std::string_view text_;
    std::size_t position_ = 0;

    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error("JSON error at byte " + std::to_string(position_) + ": " + message);
    }

    void skipWhitespace() {
        while (position_ < text_.size()) {
            const char c = text_[position_];
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                break;
            }
            ++position_;
        }
    }

    bool consume(char c) {
        if (position_ < text_.size() && text_[position_] == c) {
            ++position_;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (!consume(c)) {
            fail(std::string("expected '") + c + "'");
        }
    }

    Json parseValue() {
        if (position_ >= text_.size()) {
            fail("expected a value");
        }
        switch (text_[position_]) {
        case 'n':
            parseLiteral("null");
            return Json();
        case 't':
            parseLiteral("true");
            return Json(true);
        case 'f':
            parseLiteral("false");
            return Json(false);
        case '"':
            return Json(parseString());
        case '[':
            return parseArray();
        case '{':
            return parseObject();
        default:
            return parseNumber();
        }
    }

    void parseLiteral(std::string_view literal) {
        if (text_.substr(position_, literal.size()) != literal) {
            fail("invalid literal");
        }
        position_ += literal.size();
    }

    std::uint32_t parseHex4() {
        if (position_ + 4 > text_.size()) {
            fail("incomplete unicode escape");
        }
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[position_++];
            value <<= 4;
            if (c >= '0' && c <= '9') {
                value |= static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value |= static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                value |= static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                fail("invalid unicode escape");
            }
        }
        return value;
    }

    std::string parseString() {
        expect('"');
        std::string output;
        while (position_ < text_.size()) {
            const unsigned char c = static_cast<unsigned char>(text_[position_++]);
            if (c == '"') {
                return output;
            }
            if (c < 0x20) {
                fail("unescaped control character");
            }
            if (c != '\\') {
                output.push_back(static_cast<char>(c));
                continue;
            }
            if (position_ >= text_.size()) {
                fail("incomplete escape");
            }
            const char escaped = text_[position_++];
            switch (escaped) {
            case '"': output.push_back('"'); break;
            case '\\': output.push_back('\\'); break;
            case '/': output.push_back('/'); break;
            case 'b': output.push_back('\b'); break;
            case 'f': output.push_back('\f'); break;
            case 'n': output.push_back('\n'); break;
            case 'r': output.push_back('\r'); break;
            case 't': output.push_back('\t'); break;
            case 'u': {
                std::uint32_t codepoint = parseHex4();
                if (codepoint >= 0xD800 && codepoint <= 0xDBFF) {
                    if (position_ + 2 > text_.size() || text_[position_] != '\\' || text_[position_ + 1] != 'u') {
                        fail("missing low surrogate");
                    }
                    position_ += 2;
                    const std::uint32_t low = parseHex4();
                    if (low < 0xDC00 || low > 0xDFFF) {
                        fail("invalid low surrogate");
                    }
                    codepoint = 0x10000 + ((codepoint - 0xD800) << 10) + (low - 0xDC00);
                } else if (codepoint >= 0xDC00 && codepoint <= 0xDFFF) {
                    fail("unexpected low surrogate");
                }
                appendUtf8(output, codepoint);
                break;
            }
            default:
                fail("invalid escape");
            }
        }
        fail("unterminated string");
    }

    Json parseNumber() {
        const std::size_t start = position_;
        consume('-');
        if (consume('0')) {
            if (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
                fail("leading zero");
            }
        } else {
            if (position_ >= text_.size() || text_[position_] < '1' || text_[position_] > '9') {
                fail("invalid number");
            }
            while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
                ++position_;
            }
        }
        if (consume('.')) {
            if (position_ >= text_.size() || text_[position_] < '0' || text_[position_] > '9') {
                fail("invalid fraction");
            }
            while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
                ++position_;
            }
        }
        if (position_ < text_.size() && (text_[position_] == 'e' || text_[position_] == 'E')) {
            ++position_;
            if (position_ < text_.size() && (text_[position_] == '+' || text_[position_] == '-')) {
                ++position_;
            }
            if (position_ >= text_.size() || text_[position_] < '0' || text_[position_] > '9') {
                fail("invalid exponent");
            }
            while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
                ++position_;
            }
        }
        double value = 0.0;
        const char* first = text_.data() + start;
        const char* last = text_.data() + position_;
        const auto result = std::from_chars(first, last, value);
        if (result.ec != std::errc() || result.ptr != last) {
            fail("invalid number");
        }
        return Json(value);
    }

    Json parseArray() {
        expect('[');
        skipWhitespace();
        Json::Array values;
        if (consume(']')) {
            return Json(std::move(values));
        }
        while (true) {
            skipWhitespace();
            values.push_back(parseValue());
            skipWhitespace();
            if (consume(']')) {
                break;
            }
            expect(',');
        }
        return Json(std::move(values));
    }

    Json parseObject() {
        expect('{');
        skipWhitespace();
        Json::Object values;
        if (consume('}')) {
            return Json(std::move(values));
        }
        while (true) {
            skipWhitespace();
            if (position_ >= text_.size() || text_[position_] != '"') {
                fail("expected an object key");
            }
            std::string key = parseString();
            skipWhitespace();
            expect(':');
            skipWhitespace();
            if (!values.emplace(key, parseValue()).second) {
                fail("duplicate object key");
            }
            skipWhitespace();
            if (consume('}')) {
                break;
            }
            expect(',');
        }
        return Json(std::move(values));
    }
};

void dumpString(const std::string& value, std::ostringstream& output) {
    output << '"';
    for (const unsigned char c : value) {
        switch (c) {
        case '"': output << "\\\""; break;
        case '\\': output << "\\\\"; break;
        case '\b': output << "\\b"; break;
        case '\f': output << "\\f"; break;
        case '\n': output << "\\n"; break;
        case '\r': output << "\\r"; break;
        case '\t': output << "\\t"; break;
        default:
            if (c < 0x20) {
                output << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c)
                       << std::dec << std::setfill(' ');
            } else {
                output << static_cast<char>(c);
            }
        }
    }
    output << '"';
}

void dumpValue(const Json& value, std::ostringstream& output) {
    if (value.isNull()) {
        output << "null";
    } else if (value.isBool()) {
        output << (value.boolValue() ? "true" : "false");
    } else if (value.isNumber()) {
        output << std::setprecision(17) << value.numberValue();
    } else if (value.isString()) {
        dumpString(value.stringValue(), output);
    } else if (value.isArray()) {
        output << '[';
        bool first = true;
        for (const auto& item : value.arrayItems()) {
            if (!first) {
                output << ',';
            }
            first = false;
            dumpValue(item, output);
        }
        output << ']';
    } else {
        output << '{';
        bool first = true;
        for (const auto& [key, item] : value.objectItems()) {
            if (!first) {
                output << ',';
            }
            first = false;
            dumpString(key, output);
            output << ':';
            dumpValue(item, output);
        }
        output << '}';
    }
}

}

Json Json::parse(std::string_view text) {
    return Parser(text).run();
}

bool Json::isNull() const { return std::holds_alternative<std::nullptr_t>(value_); }
bool Json::isBool() const { return std::holds_alternative<bool>(value_); }
bool Json::isNumber() const { return std::holds_alternative<double>(value_); }
bool Json::isString() const { return std::holds_alternative<std::string>(value_); }
bool Json::isArray() const { return std::holds_alternative<Array>(value_); }
bool Json::isObject() const { return std::holds_alternative<Object>(value_); }

bool Json::boolValue() const {
    if (!isBool()) {
        throw std::logic_error("JSON value is not a boolean");
    }
    return std::get<bool>(value_);
}

double Json::numberValue() const {
    if (!isNumber()) {
        throw std::logic_error("JSON value is not a number");
    }
    return std::get<double>(value_);
}

const std::string& Json::stringValue() const {
    if (!isString()) {
        throw std::logic_error("JSON value is not a string");
    }
    return std::get<std::string>(value_);
}

const Json::Array& Json::arrayItems() const {
    if (!isArray()) {
        throw std::logic_error("JSON value is not an array");
    }
    return std::get<Array>(value_);
}

const Json::Object& Json::objectItems() const {
    if (!isObject()) {
        throw std::logic_error("JSON value is not an object");
    }
    return std::get<Object>(value_);
}

const Json& Json::at(std::string_view key) const {
    const auto& object = objectItems();
    const auto iterator = object.find(std::string(key));
    if (iterator == object.end()) {
        throw std::out_of_range("Missing JSON key: " + std::string(key));
    }
    return iterator->second;
}

bool Json::contains(std::string_view key) const {
    return isObject() && objectItems().find(std::string(key)) != objectItems().end();
}

std::string Json::dump() const {
    std::ostringstream output;
    dumpValue(*this, output);
    return output.str();
}

}
