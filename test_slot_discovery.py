import urllib.request, json, sys
req = urllib.request.Request("http://localhost:3000/api/chat/slots", method="GET")
try:
    with urllib.request.urlopen(req, timeout=3) as r:
        data = json.loads(r.read())
    slots = data if isinstance(data, list) else data.get("slots", [])
    print(f"Slots ({len(slots)}):")
    for s in slots[:5]:
        key = s.get("key", "?")
        running = s.get("running", "?")
        model = s.get("model", "?")
        print(f"  key={key} running={running} model={model}")
except Exception as e:
    print(f"Error: {e}")
