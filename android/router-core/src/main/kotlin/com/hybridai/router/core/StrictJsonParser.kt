package com.hybridai.router.core

/**
 * Pure iterative (zero-recursion) strict RFC-8259 JSON parser.
 *
 * Enforces every security invariant required by M1/M3 parity:
 * - Rejects non-RFC-8259 numeric constants (`NaN`, `Infinity`, `-Infinity`).
 * - Rejects duplicate decoded object keys (including Unicode-escaped collisions such as
 *   `"\u0061rtifact_sha256"` alongside `"artifact_sha256"`).
 * - Rejects trailing commas, comments, single-quoted strings, unescaped control chars `< 0x20`,
 *   leading zeros in numbers, malformed `\uXXXX` escapes, and trailing non-whitespace tokens.
 * - Uses an explicit heap-allocated frame stack so deeply nested JSON (e.g., depth 2,000+)
 *   NEVER throws `StackOverflowError`.
 */
sealed interface StrictJsonValue

data object StrictJsonNull : StrictJsonValue

data class StrictJsonBoolean(val value: Boolean) : StrictJsonValue

data class StrictJsonNumber(val raw: String, val doubleValue: Double) : StrictJsonValue {
    val isIntegerLiteral: Boolean
        get() = !raw.contains('.') && !raw.contains('e') && !raw.contains('E')

    fun toExactIntOrNull(): Int? {
        if (!isIntegerLiteral) return null
        return raw.toIntOrNull()
    }

    fun toExactLongOrNull(): Long? {
        if (!isIntegerLiteral) return null
        return raw.toLongOrNull()
    }
}

data class StrictJsonString(val value: String) : StrictJsonValue

data class StrictJsonArray(val elements: List<StrictJsonValue>) : StrictJsonValue

data class StrictJsonObject(val entries: Map<String, StrictJsonValue>) : StrictJsonValue {
    operator fun get(key: String): StrictJsonValue? = entries[key]
    fun containsKey(key: String): Boolean = entries.containsKey(key)
}

class StrictJsonException(message: String, cause: Throwable? = null) : RuntimeException(message, cause)

object StrictJsonParser {

    private sealed interface ContainerFrame {
        class ArrayFrame(val items: ArrayList<StrictJsonValue> = ArrayList()) : ContainerFrame
        class ObjectFrame(
            val map: LinkedHashMap<String, StrictJsonValue> = LinkedHashMap(),
            var pendingKey: String? = null,
        ) : ContainerFrame
    }

    private enum class ParseState {
        EXPECT_VALUE,
        AFTER_VALUE,
        EXPECT_OBJECT_KEY_OR_END,
        EXPECT_OBJECT_KEY,
        EXPECT_ARRAY_ITEM_OR_END,
    }

    fun parse(input: String): StrictJsonValue {
        val len = input.length
        var pos = 0

        fun skipWs() {
            while (pos < len) {
                when (input[pos]) {
                    ' ', '\t', '\r', '\n' -> pos++
                    else -> return
                }
            }
        }

        fun fail(msg: String): Nothing {
            throw StrictJsonException("$msg at position $pos")
        }

        fun parseHex4(): Int {
            if (pos + 4 > len) fail("Truncated \\uXXXX escape")
            var acc = 0
            for (k in 0 until 4) {
                val ch = input[pos++]
                val digit = when (ch) {
                    in '0'..'9' -> ch.code - '0'.code
                    in 'a'..'f' -> ch.code - 'a'.code + 10
                    in 'A'..'F' -> ch.code - 'A'.code + 10
                    else -> fail("Invalid hex digit '$ch' in \\uXXXX escape")
                }
                acc = (acc shl 4) or digit
            }
            return acc
        }

        fun parseString(): String {
            if (pos >= len || input[pos] != '"') fail("Expected '\"'")
            pos++ // consume opening quote
            val sb = StringBuilder()
            while (pos < len) {
                val ch = input[pos++]
                when {
                    ch == '"' -> return sb.toString()
                    ch == '\\' -> {
                        if (pos >= len) fail("Unterminated escape sequence")
                        when (val esc = input[pos++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                val codeUnit = parseHex4()
                                sb.append(codeUnit.toChar())
                            }
                            else -> fail("Invalid escape character '\\$esc'")
                        }
                    }
                    ch.code < 0x20 -> fail("Unescaped control character 0x${ch.code.toString(16)} in string")
                    else -> sb.append(ch)
                }
            }
            fail("Unterminated JSON string")
        }

        fun parseNumber(): StrictJsonNumber {
            val start = pos
            if (pos < len && input[pos] == '-') pos++
            if (pos >= len) fail("Unexpected end of input in number")
            when (input[pos]) {
                '0' -> {
                    pos++
                    if (pos < len && input[pos] in '0'..'9') {
                        fail("Leading zero not allowed in RFC-8259 JSON number")
                    }
                }
                in '1'..'9' -> {
                    pos++
                    while (pos < len && input[pos] in '0'..'9') pos++
                }
                else -> fail("Invalid character '${input[pos]}' in number")
            }
            if (pos < len && input[pos] == '.') {
                pos++
                if (pos >= len || input[pos] !in '0'..'9') {
                    fail("Expected digit after decimal point")
                }
                while (pos < len && input[pos] in '0'..'9') pos++
            }
            if (pos < len && (input[pos] == 'e' || input[pos] == 'E')) {
                pos++
                if (pos < len && (input[pos] == '+' || input[pos] == '-')) pos++
                if (pos >= len || input[pos] !in '0'..'9') {
                    fail("Expected digit in exponent")
                }
                while (pos < len && input[pos] in '0'..'9') pos++
            }
            val raw = input.substring(start, pos)
            val doubleVal = raw.toDoubleOrNull()
                ?: fail("Malformed numeric literal '$raw'")
            if (!doubleVal.isFinite()) {
                fail("Non-finite numeric literal '$raw' is not allowed in strict RFC-8259 JSON")
            }
            return StrictJsonNumber(raw, doubleVal)
        }

        fun parseLiteral(expected: String, value: StrictJsonValue): StrictJsonValue {
            if (input.regionMatches(pos, expected, 0, expected.length)) {
                pos += expected.length
                return value
            }
            fail("Unexpected token")
        }

        val stack = ArrayDeque<ContainerFrame>()
        var rootValue: StrictJsonValue? = null
        var state = ParseState.EXPECT_VALUE

        fun attachValue(value: StrictJsonValue) {
            if (stack.isEmpty()) {
                rootValue = value
                state = ParseState.AFTER_VALUE
            } else {
                when (val top = stack.last()) {
                    is ContainerFrame.ArrayFrame -> {
                        top.items.add(value)
                        state = ParseState.AFTER_VALUE
                    }
                    is ContainerFrame.ObjectFrame -> {
                        val key = top.pendingKey
                            ?: fail("Internal parser error: missing pending key")
                        if (top.map.containsKey(key)) {
                            throw StrictJsonException("Duplicate JSON object key not allowed: '$key'")
                        }
                        top.map[key] = value
                        top.pendingKey = null
                        state = ParseState.AFTER_VALUE
                    }
                }
            }
        }

        while (true) {
            skipWs()
            when (state) {
                ParseState.EXPECT_VALUE -> {
                    if (pos >= len) fail("Unexpected end of JSON input")
                    when (val ch = input[pos]) {
                        '{' -> {
                            pos++
                            stack.addLast(ContainerFrame.ObjectFrame())
                            state = ParseState.EXPECT_OBJECT_KEY_OR_END
                        }
                        '[' -> {
                            pos++
                            stack.addLast(ContainerFrame.ArrayFrame())
                            state = ParseState.EXPECT_ARRAY_ITEM_OR_END
                        }
                        '"' -> attachValue(StrictJsonString(parseString()))
                        't' -> attachValue(parseLiteral("true", StrictJsonBoolean(true)))
                        'f' -> attachValue(parseLiteral("false", StrictJsonBoolean(false)))
                        'n' -> attachValue(parseLiteral("null", StrictJsonNull))
                        '-', in '0'..'9' -> attachValue(parseNumber())
                        'N', 'I' -> fail("Non-RFC-8259 JSON constant starting with '$ch' is not allowed")
                        else -> fail("Unexpected character '$ch'")
                    }
                }

                ParseState.EXPECT_ARRAY_ITEM_OR_END -> {
                    if (pos >= len) fail("Unterminated JSON array")
                    if (input[pos] == ']') {
                        pos++
                        val frame = stack.removeLast() as ContainerFrame.ArrayFrame
                        attachValue(StrictJsonArray(frame.items))
                    } else {
                        state = ParseState.EXPECT_VALUE
                    }
                }

                ParseState.EXPECT_OBJECT_KEY_OR_END -> {
                    if (pos >= len) fail("Unterminated JSON object")
                    if (input[pos] == '}') {
                        pos++
                        val frame = stack.removeLast() as ContainerFrame.ObjectFrame
                        attachValue(StrictJsonObject(frame.map))
                    } else {
                        state = ParseState.EXPECT_OBJECT_KEY
                    }
                }

                ParseState.EXPECT_OBJECT_KEY -> {
                    if (pos >= len || input[pos] != '"') {
                        fail("Expected string key in JSON object")
                    }
                    val key = parseString()
                    val top = stack.last() as ContainerFrame.ObjectFrame
                    if (top.map.containsKey(key)) {
                        throw StrictJsonException("Duplicate JSON object key not allowed: '$key'")
                    }
                    skipWs()
                    if (pos >= len || input[pos] != ':') {
                        fail("Expected ':' after object key '$key'")
                    }
                    pos++
                    top.pendingKey = key
                    state = ParseState.EXPECT_VALUE
                }

                ParseState.AFTER_VALUE -> {
                    if (stack.isEmpty()) {
                        if (pos != len) {
                            fail("Trailing non-whitespace character '${input[pos]}'")
                        }
                        return rootValue ?: fail("Empty JSON input")
                    }
                    if (pos >= len) fail("Unexpected end of input inside container")
                    when (val top = stack.last()) {
                        is ContainerFrame.ArrayFrame -> {
                            when (input[pos]) {
                                ',' -> {
                                    pos++
                                    state = ParseState.EXPECT_VALUE
                                }
                                ']' -> {
                                    pos++
                                    stack.removeLast()
                                    attachValue(StrictJsonArray(top.items))
                                }
                                else -> fail("Expected ',' or ']' in array, got '${input[pos]}'")
                            }
                        }
                        is ContainerFrame.ObjectFrame -> {
                            when (input[pos]) {
                                ',' -> {
                                    pos++
                                    state = ParseState.EXPECT_OBJECT_KEY
                                }
                                '}' -> {
                                    pos++
                                    stack.removeLast()
                                    attachValue(StrictJsonObject(top.map))
                                }
                                else -> fail("Expected ',' or '}' in object, got '${input[pos]}'")
                            }
                        }
                    }
                }
            }
        }
    }

    private sealed interface ConvFrame {
        class Arr(
            val src: StrictJsonArray,
            var idx: Int = 0,
            val out: ArrayList<Any?> = ArrayList(src.elements.size),
        ) : ConvFrame

        class Obj(
            val keys: List<String>,
            val vals: List<StrictJsonValue>,
            var idx: Int = 0,
            val out: LinkedHashMap<String, Any?> = LinkedHashMap(keys.size),
        ) : ConvFrame
    }

    /**
     * Iterative helper converting a [StrictJsonValue] tree to plain Kotlin primitives/maps/lists.
     */
    fun toPlainKotlin(root: StrictJsonValue): Any? {
        val convStack = ArrayDeque<ConvFrame>()
        var current: StrictJsonValue? = root
        var resolved: Any? = null
        var hasResolved = false

        while (true) {
            if (!hasResolved) {
                val node = current!!
                when (node) {
                    StrictJsonNull -> {
                        resolved = null
                        hasResolved = true
                    }
                    is StrictJsonBoolean -> {
                        resolved = node.value
                        hasResolved = true
                    }
                    is StrictJsonNumber -> {
                        resolved = node.toExactLongOrNull() ?: node.doubleValue
                        hasResolved = true
                    }
                    is StrictJsonString -> {
                        resolved = node.value
                        hasResolved = true
                    }
                    is StrictJsonArray -> {
                        if (node.elements.isEmpty()) {
                            resolved = emptyList<Any?>()
                            hasResolved = true
                        } else {
                            convStack.addLast(ConvFrame.Arr(node))
                            current = node.elements[0]
                        }
                    }
                    is StrictJsonObject -> {
                        if (node.entries.isEmpty()) {
                            resolved = emptyMap<String, Any?>()
                            hasResolved = true
                        } else {
                            val keys = node.entries.keys.toList()
                            val vals = node.entries.values.toList()
                            convStack.addLast(ConvFrame.Obj(keys, vals))
                            current = vals[0]
                        }
                    }
                }
            } else {
                if (convStack.isEmpty()) {
                    return resolved
                }
                when (val top = convStack.last()) {
                    is ConvFrame.Arr -> {
                        top.out.add(resolved)
                        top.idx++
                        if (top.idx < top.src.elements.size) {
                            current = top.src.elements[top.idx]
                            hasResolved = false
                        } else {
                            convStack.removeLast()
                            resolved = top.out
                            hasResolved = true
                        }
                    }
                    is ConvFrame.Obj -> {
                        top.out[top.keys[top.idx]] = resolved
                        top.idx++
                        if (top.idx < top.vals.size) {
                            current = top.vals[top.idx]
                            hasResolved = false
                        } else {
                            convStack.removeLast()
                            resolved = top.out
                            hasResolved = true
                        }
                    }
                }
            }
        }
    }
}
