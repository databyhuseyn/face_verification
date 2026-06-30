"""
Person Metadata Manager
========================
Manage metadata profiles for enrolled people.
This metadata is passed to the LLM for personalised greetings.

Usage
-----
List all profiles:
    python manage_metadata.py --list

View a profile:
    python manage_metadata.py --view <name>

Edit a profile interactively:
    python manage_metadata.py --edit <name>

Set a specific field:
    python manage_metadata.py --set <name> <field> <value>

Export all metadata (for LLM context):
    python manage_metadata.py --export
"""

import sys
import os
import json

METADATA_FILE = os.path.join(os.path.dirname(__file__), "person_metadata.json")


def load_metadata() -> dict:
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_metadata(data: dict):
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def ensure_profile(data: dict, name: str) -> dict:
    """Ensure a profile exists with all default fields."""
    if name not in data:
        data[name] = {}
    defaults = {
        "full_name": name.capitalize(),
        "role": "",
        "department": "",
        "bio": "",
        "interests": [],
        "preferred_language": "az",
        "notes": "",
    }
    for key, default in defaults.items():
        if key not in data[name]:
            data[name][key] = default
    return data


def list_profiles():
    data = load_metadata()
    if not data:
        print("No profiles found.")
        return
    print(f"\n{'Name':<15} {'Full Name':<20} {'Role':<20} {'Department':<15}")
    print("-" * 70)
    for name, meta in sorted(data.items()):
        print(f"{name:<15} {meta.get('full_name', ''):<20} {meta.get('role', ''):<20} {meta.get('department', ''):<15}")
    print()


def view_profile(name: str):
    data = load_metadata()
    if name not in data:
        print(f"No profile for '{name}'")
        return
    meta = data[name]
    print(f"\n── Profile: {name} ──")
    for key, val in meta.items():
        if isinstance(val, list):
            val = ", ".join(val) if val else "(none)"
        print(f"  {key:<20}: {val}")
    print()


def edit_profile(name: str):
    data = load_metadata()
    data = ensure_profile(data, name)
    meta = data[name]

    print(f"\nEditing profile for '{name}' (press Enter to keep current value):\n")

    fields = [
        ("full_name", "Full name"),
        ("role", "Role/title"),
        ("department", "Department"),
        ("bio", "Short bio"),
        ("interests", "Interests (comma-separated)"),
        ("preferred_language", "Preferred language (az/en/tr)"),
        ("notes", "Additional notes for LLM"),
    ]

    for field, label in fields:
        current = meta.get(field, "")
        if isinstance(current, list):
            current_display = ", ".join(current) if current else ""
        else:
            current_display = current

        new_val = input(f"  {label} [{current_display}]: ").strip()

        if new_val:
            if field == "interests":
                meta[field] = [x.strip() for x in new_val.split(",") if x.strip()]
            else:
                meta[field] = new_val

    data[name] = meta
    save_metadata(data)
    print(f"\n✓ Profile for '{name}' updated.")


def set_field(name: str, field: str, value: str):
    data = load_metadata()
    data = ensure_profile(data, name)

    if field == "interests":
        data[name][field] = [x.strip() for x in value.split(",") if x.strip()]
    else:
        data[name][field] = value

    save_metadata(data)
    print(f"✓ {name}.{field} = {value}")


def export_for_llm():
    """Export all metadata as a structured context block for LLM consumption."""
    data = load_metadata()
    if not data:
        print("No profiles to export.")
        return

    lines = ["# Known People Profiles\n"]
    for name, meta in sorted(data.items()):
        lines.append(f"## {meta.get('full_name', name)}")
        lines.append(f"- **ID**: {name}")
        if meta.get("role"):
            lines.append(f"- **Role**: {meta['role']}")
        if meta.get("department"):
            lines.append(f"- **Department**: {meta['department']}")
        if meta.get("bio"):
            lines.append(f"- **Bio**: {meta['bio']}")
        if meta.get("interests"):
            lines.append(f"- **Interests**: {', '.join(meta['interests'])}")
        if meta.get("preferred_language"):
            lines.append(f"- **Preferred Language**: {meta['preferred_language']}")
        if meta.get("notes"):
            lines.append(f"- **Notes**: {meta['notes']}")
        lines.append("")

    output = "\n".join(lines)
    print(output)
    return output


def sync_with_known_faces():
    """Auto-create profiles for enrolled people who don't have metadata yet."""
    known_faces_dir = os.path.join(os.path.dirname(__file__), "known_faces")
    if not os.path.exists(known_faces_dir):
        return

    names = set()
    for fname in os.listdir(known_faces_dir):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            # extract name: "huseyn_0.jpg" → "huseyn"
            base = os.path.splitext(fname)[0]
            parts = base.rsplit("_", 1)
            if len(parts) == 2 and parts[1].isdigit():
                names.add(parts[0])
            else:
                names.add(base)

    data = load_metadata()
    added = []
    for name in sorted(names):
        if name not in data:
            data = ensure_profile(data, name)
            added.append(name)

    if added:
        save_metadata(data)
        print(f"✓ Auto-created profiles for: {', '.join(added)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "--list":
        list_profiles()
    elif cmd == "--view":
        if len(sys.argv) < 3:
            print("Usage: --view <name>")
            sys.exit(1)
        view_profile(sys.argv[2])
    elif cmd == "--edit":
        if len(sys.argv) < 3:
            print("Usage: --edit <name>")
            sys.exit(1)
        edit_profile(sys.argv[2])
    elif cmd == "--set":
        if len(sys.argv) < 5:
            print("Usage: --set <name> <field> <value>")
            sys.exit(1)
        set_field(sys.argv[2], sys.argv[3], " ".join(sys.argv[4:]))
    elif cmd == "--export":
        export_for_llm()
    elif cmd == "--sync":
        sync_with_known_faces()
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
