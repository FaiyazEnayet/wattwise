package com.wattwise.registry;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Strict RFC-8259 JSON parser rejecting NaN/Infinity tokens and preserving object insertion order.
 */
public final class JsonValue {
    private JsonValue() {}

    public static Object parse(String text) {
        Parser p = new Parser(text);
        Object value = p.readValue();
        p.skipWhitespace();
        if (!p.eof()) {
            throw new IllegalArgumentException("Unexpected trailing JSON content at index " + p.pos);
        }
        return value;
    }

    @SuppressWarnings("unchecked")
    public static Map<String, Object> parseObject(String text) {
        Object v = parse(text);
        if (!(v instanceof Map<?, ?>)) {
            throw new IllegalArgumentException("JSON document must be an object");
        }
        return (Map<String, Object>) v;
    }

    public static String stringify(Object value) {
        StringBuilder sb = new StringBuilder();
        write(value, sb, false, 0);
        return sb.toString();
    }

    public static String stringifyPretty(Object value) {
        StringBuilder sb = new StringBuilder();
        write(value, sb, true, 0);
        return sb.toString();
    }

    @SuppressWarnings("unchecked")
    private static void write(Object v, StringBuilder sb, boolean pretty, int indent) {
        if (v == null) {
            sb.append("null");
        } else if (v instanceof Boolean b) {
            sb.append(b ? "true" : "false");
        } else if (v instanceof Number n) {
            double d = n.doubleValue();
            if (!Double.isFinite(d)) {
                throw new IllegalArgumentException("Cannot serialize non-finite number: " + n);
            }
            sb.append(n);
        } else if (v instanceof String s) {
            quoteString(s, sb);
        } else if (v instanceof List<?> list) {
            sb.append('[');
            if (pretty && !list.isEmpty()) sb.append('\n');
            for (int i = 0; i < list.size(); i++) {
                if (pretty) sb.append("  ".repeat(indent + 1));
                write(list.get(i), sb, pretty, indent + 1);
                if (i + 1 < list.size()) sb.append(',');
                if (pretty) sb.append('\n');
            }
            if (pretty && !list.isEmpty()) sb.append("  ".repeat(indent));
            sb.append(']');
        } else if (v instanceof Map<?, ?> map) {
            sb.append('{');
            if (pretty && !map.isEmpty()) sb.append('\n');
            int i = 0;
            for (Map.Entry<Object, Object> e : ((Map<Object, Object>) map).entrySet()) {
                if (pretty) sb.append("  ".repeat(indent + 1));
                quoteString(String.valueOf(e.getKey()), sb);
                sb.append(pretty ? ": " : ":");
                write(e.getValue(), sb, pretty, indent + 1);
                if (++i < map.size()) sb.append(',');
                if (pretty) sb.append('\n');
            }
            if (pretty && !map.isEmpty()) sb.append("  ".repeat(indent));
            sb.append('}');
        } else {
            quoteString(String.valueOf(v), sb);
        }
    }

    private static void quoteString(String s, StringBuilder sb) {
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        sb.append('"');
    }

    private static final class Parser {
        private final String s;
        private int pos = 0;

        Parser(String s) {
            this.s = s;
        }

        boolean eof() {
            return pos >= s.length();
        }

        void skipWhitespace() {
            while (!eof()) {
                char c = s.charAt(pos);
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                    pos++;
                } else {
                    break;
                }
            }
        }

        Object readValue() {
            skipWhitespace();
            if (eof()) throw error("Unexpected end of JSON");
            char c = s.charAt(pos);
            return switch (c) {
                case '{' -> readObject();
                case '[' -> readArray();
                case '"' -> readString();
                case 't' -> readLiteral("true", Boolean.TRUE);
                case 'f' -> readLiteral("false", Boolean.FALSE);
                case 'n' -> readLiteral("null", null);
                default -> {
                    if (c == '-' || (c >= '0' && c <= '9')) {
                        yield readNumber();
                    }
                    throw error("Invalid JSON token starting with '" + c + "'");
                }
            };
        }

        private Map<String, Object> readObject() {
            pos++; // '{'
            Map<String, Object> map = new LinkedHashMap<>();
            skipWhitespace();
            if (!eof() && s.charAt(pos) == '}') {
                pos++;
                return Collections.unmodifiableMap(map);
            }
            while (true) {
                skipWhitespace();
                if (eof() || s.charAt(pos) != '"') throw error("Expected string key");
                String key = readString();
                skipWhitespace();
                if (eof() || s.charAt(pos) != ':') throw error("Expected ':' after key");
                pos++;
                Object val = readValue();
                map.put(key, val);
                skipWhitespace();
                if (eof()) throw error("Unterminated object");
                char sep = s.charAt(pos++);
                if (sep == '}') break;
                if (sep != ',') throw error("Expected ',' or '}' in object");
            }
            return Collections.unmodifiableMap(map);
        }

        private List<Object> readArray() {
            pos++; // '['
            List<Object> list = new ArrayList<>();
            skipWhitespace();
            if (!eof() && s.charAt(pos) == ']') {
                pos++;
                return Collections.unmodifiableList(list);
            }
            while (true) {
                list.add(readValue());
                skipWhitespace();
                if (eof()) throw error("Unterminated array");
                char sep = s.charAt(pos++);
                if (sep == ']') break;
                if (sep != ',') throw error("Expected ',' or ']' in array");
            }
            return Collections.unmodifiableList(list);
        }

        private String readString() {
            pos++; // '"'
            StringBuilder sb = new StringBuilder();
            while (!eof()) {
                char c = s.charAt(pos++);
                if (c == '"') return sb.toString();
                if (c == '\\') {
                    if (eof()) throw error("Unterminated escape sequence");
                    char esc = s.charAt(pos++);
                    switch (esc) {
                        case '"' -> sb.append('"');
                        case '\\' -> sb.append('\\');
                        case '/' -> sb.append('/');
                        case 'b' -> sb.append('\b');
                        case 'f' -> sb.append('\f');
                        case 'n' -> sb.append('\n');
                        case 'r' -> sb.append('\r');
                        case 't' -> sb.append('\t');
                        case 'u' -> {
                            if (pos + 4 > s.length()) throw error("Incomplete unicode escape");
                            String hex = s.substring(pos, pos + 4);
                            pos += 4;
                            sb.append((char) Integer.parseInt(hex, 16));
                        }
                        default -> throw error("Invalid escape '\\" + esc + "'");
                    }
                } else {
                    sb.append(c);
                }
            }
            throw error("Unterminated string");
        }

        private Object readLiteral(String lit, Object value) {
            if (!s.startsWith(lit, pos)) {
                throw error("Expected literal " + lit);
            }
            pos += lit.length();
            return value;
        }

        private Number readNumber() {
            int start = pos;
            if (s.charAt(pos) == '-') pos++;
            boolean isFloat = false;
            while (!eof() && Character.isDigit(s.charAt(pos))) pos++;
            if (!eof() && s.charAt(pos) == '.') {
                isFloat = true;
                pos++;
                while (!eof() && Character.isDigit(s.charAt(pos))) pos++;
            }
            if (!eof() && (s.charAt(pos) == 'e' || s.charAt(pos) == 'E')) {
                isFloat = true;
                pos++;
                if (!eof() && (s.charAt(pos) == '+' || s.charAt(pos) == '-')) pos++;
                while (!eof() && Character.isDigit(s.charAt(pos))) pos++;
            }
            String token = s.substring(start, pos);
            if (!isFloat) {
                try {
                    return Long.parseLong(token);
                } catch (NumberFormatException ignored) {
                    return Double.parseDouble(token);
                }
            }
            double val = Double.parseDouble(token);
            if (!Double.isFinite(val)) {
                throw error("Non-finite JSON number: " + token);
            }
            return val;
        }

        private IllegalArgumentException error(String msg) {
            return new IllegalArgumentException(msg + " at index " + pos);
        }
    }
}
