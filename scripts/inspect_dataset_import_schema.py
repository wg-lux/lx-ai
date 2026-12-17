
from django.apps import apps
from django.db import connection

KEYWORDS = (
    "dataset",
    "affiliation",
    "annotation",
    "video",
    "label",
    "information",
    "source",
    "modelmeta",
    "frame",
    "segment",
)

def short(value, limit=100):
    result = repr(value)
    return result if len(result) <= limit else result[:limit] + "..."

print("\n" + "=" * 90)
print("LX-AI DATABASE INSPECTION")
print("=" * 90)

print("Database vendor:", connection.vendor)
print("Database name:", connection.settings_dict.get("NAME"))
print("Database tables:")

for table in connection.introspection.table_names():
    print("  ", table)

models = list(apps.get_models())

print("\n" + "=" * 90)
print("ALL DJANGO MODELS AND RELATIONSHIPS")
print("=" * 90)

for model in models:
    meta = model._meta
    print(f"\nMODEL: {meta.label}")
    print("TABLE:", meta.db_table)

    try:
        print("RECORD COUNT:", model._default_manager.count())
    except Exception as exc:
        print("RECORD COUNT ERROR:", exc)

    for field in meta.concrete_fields:
        details = [
            f"type={field.get_internal_type()}",
            f"null={field.null}",
            f"blank={field.blank}",
            f"unique={field.unique}",
        ]

        if field.is_relation:
            details.append(
                f"related_model={field.related_model._meta.label}"
            )
            details.append(f"column={field.column}")

        if field.choices:
            details.append(f"choices={list(field.choices)[:15]}")

        print(f"  {field.name} ({field.attname}): " + ", ".join(details))

print("\n" + "=" * 90)
print("RELEVANT MODELS: EXISTING DATABASE VALUES")
print("=" * 90)

for model in models:
    meta = model._meta

    searchable = (
        meta.model_name.lower(),
        meta.app_label.lower(),
        *(field.name.lower() for field in meta.concrete_fields),
    )

    if not any(
        keyword in item
        for item in searchable
        for keyword in KEYWORDS
    ):
        continue

    manager = model._default_manager

    try:
        count = manager.count()
        print(f"\nMODEL: {meta.label} | COUNT: {count}")

        fields = list(meta.concrete_fields)

        # Keep the sample readable and avoid loading large file/blob fields.
        selected = [
            field for field in fields
            if field.get_internal_type() not in (
                "BinaryField",
                "FileField",
                "ImageField",
            )
        ][:15]

        field_names = [field.attname for field in selected]

        for row in manager.all().values(*field_names)[:5]:
            print(" ", {
                key: short(value)
                for key, value in row.items()
            })

    except Exception as exc:
        print("  INSPECTION ERROR:", repr(exc))

print("\n" + "=" * 90)
print("DATABASE INSPECTION COMPLETE")
print("=" * 90)
