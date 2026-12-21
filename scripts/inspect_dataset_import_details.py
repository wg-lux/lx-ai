from django.apps import apps
from django.db import connection
from django.db.migrations.recorder import MigrationRecorder


def heading(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def inspect_model(model):
    meta = model._meta
    print(f"\nMODEL: {meta.label}")
    print("TABLE:", meta.db_table)

    try:
        with connection.cursor() as cursor:
            description = connection.introspection.get_table_description(
                cursor, meta.db_table
            )
            actual_columns = {column.name for column in description}

        print("ACTUAL DATABASE COLUMNS:", sorted(actual_columns))

        expected_columns = {field.column for field in meta.concrete_fields}
        print("EXPECTED ORM COLUMNS:", sorted(expected_columns))
        print("MISSING FROM DATABASE:", sorted(expected_columns - actual_columns))

    except Exception as exc:
        print("DATABASE INSPECTION ERROR:", repr(exc))

    print("FIELDS:")
    for field in meta.concrete_fields:
        related = (
            field.related_model._meta.label
            if field.is_relation and field.related_model
            else None
        )
        print(
            f"  {field.name}: {field.get_internal_type()}, "
            f"null={field.null}, related_model={related}"
        )

    print("MANY-TO-MANY:")
    for field in meta.many_to_many:
        print(
            f"  {field.name}: {field.related_model._meta.label}, "
            f"through={field.remote_field.through._meta.db_table}"
        )


heading("1. DATABASE TABLES RELATED TO AFFILIATION")

with connection.cursor() as cursor:
    tables = connection.introspection.table_names()

for table in tables:
    if any(
        word in table.lower()
        for word in ("affiliation", "center", "organization", "institution")
    ):
        print(table)

heading("2. IMPORTANT MODEL DEFINITIONS")

for model_name in (
    "AIDataSet",
    "VideoFile",
    "Frame",
    "ImageClassificationAnnotation",
    "Label",
    "InformationSource",
    "Center",
    "CenterResource",
):
    try:
        model = apps.get_model("endoreg_db", model_name)
        inspect_model(model)
    except LookupError:
        print("MODEL NOT FOUND:", model_name)

heading("3. EXISTING DATASET RECORDS")

Dataset = apps.get_model("endoreg_db", "AIDataSet")

for dataset in Dataset.objects.all():
    print(
        {
            "id": dataset.pk,
            "name": dataset.name,
            "description": dataset.description,
            "ai_model_type": dataset.ai_model_type,
            "dataset_type": dataset.dataset_type,
            "is_active": dataset.is_active,
        }
    )

heading("4. EXISTING LABELS")

Label = apps.get_model("endoreg_db", "Label")

for label in Label.objects.all().order_by("id"):
    print(
        {
            "id": label.pk,
            "name": label.name,
            "label_type_id": label.label_type_id,
        }
    )

heading("5. EXISTING INFORMATION SOURCES")

InformationSource = apps.get_model("endoreg_db", "InformationSource")

for source in InformationSource.objects.all().order_by("id"):
    print(
        {
            "id": source.pk,
            "name": source.name,
            "abbreviation": source.abbreviation,
            "description": source.description,
        }
    )

heading("6. EXISTING CENTERS")

Center = apps.get_model("endoreg_db", "Center")

for center in Center.objects.all():
    print(
        {
            "id": center.pk,
            "values": {
                field.attname: getattr(center, field.attname)
                for field in center._meta.concrete_fields
                if field.name != "id"
            },
        }
    )

heading("7. MIGRATION STATUS")

try:
    recorder = MigrationRecorder(connection)
    applied = recorder.applied_migrations()

    for app, name in sorted(applied):
        if app in ("endoreg_db", "lx_ai", "lx_dtypes_django"):
            print(app, name)

except Exception as exc:
    print("MIGRATION INSPECTION ERROR:", repr(exc))

heading("INSPECTION COMPLETE")
