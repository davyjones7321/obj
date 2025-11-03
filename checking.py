import os

# safer absolute path
classesFile = os.path.join(os.path.dirname(__file__), "coco.names")

print("🔎 Checking path:", classesFile)
print("📂 Folder contents:", os.listdir(os.path.dirname(__file__)))

if not os.path.exists(classesFile):
    print("❌ coco.names NOT FOUND!")
else:
    print("✅ coco.names FOUND successfully!")
