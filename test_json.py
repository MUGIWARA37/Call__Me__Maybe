import json

# Test what happens if the model generated token 78045 '\\[', which is literally a backslash and a bracket.
raw1 = "\\[aeiouAEIOU\\]"
print("raw1 length:", len(raw1), raw1)
fixed1 = raw1.replace("\\[", "[").replace("\\]", "]")
print("fixed1:", fixed1)
print("json1:", json.loads(f'"{fixed1}"'))

# Test if it generated two backslashes
raw2 = "\\\\[aeiouAEIOU\\\\]"
print("raw2 length:", len(raw2), raw2)
fixed2 = raw2.replace("\\[", "[").replace("\\]", "]")
print("fixed2:", fixed2)
print("json2:", json.loads(f'"{fixed2}"'))

