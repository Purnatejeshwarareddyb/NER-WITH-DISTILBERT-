"""
Setup script to create project structure and sample data
"""
import os


def create_directories():
    """Create necessary directories"""
    dirs = ['models', 'data', 'utils', 'outputs']
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✅ Directories created successfully!")


def create_sample_data():
    """Create sample training and test data in IOB format"""

    # Training data (400+ tokens)
    train_data = """Supreme B-ORG
Court I-ORG
of I-ORG
India I-ORG
delivered O
judgment O
on O
12th B-DATE
July I-DATE
2024 I-DATE
. O

Justice B-PERSON
Ravi I-PERSON
Menon I-PERSON
presided O
over O
the O
case O
. O

Section B-LAW
420 I-LAW
of O
the O
Indian B-LAW
Penal I-LAW
Code I-LAW
was O
invoked O
. O

The O
petitioner O
cited O
Kesavananda B-CASE
Bharati I-CASE
v. I-CASE
State I-CASE
of I-CASE
Kerala I-CASE
case O
. O

Delhi B-ORG
High I-ORG
Court I-ORG
heard O
the O
matter O
on O
5th B-DATE
March I-DATE
2023 I-DATE
. O

Chief B-PERSON
Justice I-PERSON
D.Y. I-PERSON
Chandrachud I-PERSON
delivered O
the O
verdict O
. O

Article B-LAW
21 I-LAW
of O
the O
Constitution B-LAW
of I-LAW
India I-LAW
guarantees O
life O
. O

The O
case O
was O
filed O
in O
January B-DATE
2022 I-DATE
. O

National B-ORG
Human I-ORG
Rights I-ORG
Commission I-ORG
intervened O
. O

Section B-LAW
302 I-LAW
IPC I-LAW
deals O
with O
murder O
. O

Bombay B-ORG
High I-ORG
Court I-ORG
dismissed O
the O
appeal O
. O

The O
Hon'ble O
Justice B-PERSON
Sanjay I-PERSON
Kishan I-PERSON
Kaul I-PERSON
observed O
. O

The O
judgment O
referenced O
Maneka B-CASE
Gandhi I-CASE
case I-CASE
. O

Code B-LAW
of I-LAW
Criminal I-LAW
Procedure I-LAW
1973 I-LAW
applies O
. O

The O
hearing O
concluded O
on O
15th B-DATE
August I-DATE
2024 I-DATE
. O

Supreme B-ORG
Court I-ORG
Bar I-ORG
Association I-ORG
filed O
PIL O
. O

Justice B-PERSON
Abhay I-PERSON
S. I-PERSON
Oka I-PERSON
concurred O
. O

Section B-LAW
498A I-LAW
IPC I-LAW
addresses O
cruelty O
. O

Calcutta B-ORG
High I-ORG
Court I-ORG
granted O
bail O
. O

The O
matter O
was O
listed O
on O
20th B-DATE
December I-DATE
2023 I-DATE
. O

Advocate B-PERSON
Harish I-PERSON
Salve I-PERSON
appeared O
. O

Indian B-LAW
Evidence I-LAW
Act I-LAW
1872 I-LAW
was O
cited O
. O

Vishaka B-CASE
v. I-CASE
State I-CASE
of I-CASE
Rajasthan I-CASE
guidelines O
. O

The O
court O
adjourned O
to O
3rd B-DATE
November I-DATE
2024 I-DATE
. O

Madras B-ORG
High I-ORG
Court I-ORG
issued O
notice O
. O

Justice B-PERSON
B.R. I-PERSON
Gavai I-PERSON
delivered O
opinion O
. O

Article B-LAW
14 I-LAW
ensures O
equality O
. O

Gujarat B-ORG
High I-ORG
Court I-ORG
upheld O
conviction O
. O

The O
trial O
commenced O
on O
7th B-DATE
June I-DATE
2022 I-DATE
. O

Senior B-PERSON
Advocate I-PERSON
Kapil I-PERSON
Sibal I-PERSON
argued O
. O

Section B-LAW
377 I-LAW
was O
decriminalized O
. O

A.K. B-CASE
Gopalan I-CASE
v. I-CASE
State I-CASE
precedent O
. O

The O
order O
was O
passed O
on O
18th B-DATE
February I-DATE
2024 I-DATE
. O

Karnataka B-ORG
High I-ORG
Court I-ORG
reserved O
judgment O
. O

Justice B-PERSON
Indira I-PERSON
Banerjee I-PERSON
dissented O
. O

Motor B-LAW
Vehicles I-LAW
Act I-LAW
1988 I-LAW
applies O
. O

Allahabad B-ORG
High I-ORG
Court I-ORG
quashed O
FIR O
. O

The O
verdict O
came O
on O
9th B-DATE
September I-DATE
2023 I-DATE
. O"""

    # Test data (100+ tokens)
    test_data = """The O
Supreme B-ORG
Court I-ORG
bench O
comprised O
Justice B-PERSON
N.V. I-PERSON
Ramana I-PERSON
. O

Section B-LAW
124A I-LAW
IPC I-LAW
sedition O
law O
. O

The O
case O
Shreya B-CASE
Singhal I-CASE
v. I-CASE
Union I-CASE
was O
cited O
. O

Hearing O
scheduled O
for O
25th B-DATE
October I-DATE
2024 I-DATE
. O

Punjab B-ORG
and I-ORG
Haryana I-ORG
High I-ORG
Court I-ORG
delivered O
verdict O
. O

Justice B-PERSON
K.M. I-PERSON
Joseph I-PERSON
authored O
judgment O
. O

Right B-LAW
to I-LAW
Information I-LAW
Act I-LAW
2005 I-LAW
applies O
. O

The O
judgment O
referenced O
Navtej B-CASE
Singh I-CASE
Johar I-CASE
case I-CASE
. O

Order O
passed O
on O
30th B-DATE
April I-DATE
2023 I-DATE
. O

Central B-ORG
Bureau I-ORG
of I-ORG
Investigation I-ORG
probed O
. O

Advocate B-PERSON
Mukul I-PERSON
Rohatgi I-PERSON
represented O
. O

Article B-LAW
32 I-LAW
provides O
remedies O
. O

Rajasthan B-ORG
High I-ORG
Court I-ORG
stayed O
proceedings O
. O

Proceedings O
adjourned O
to O
14th B-DATE
January I-DATE
2025 I-DATE
. O"""

    with open('data/train.txt', 'w', encoding='utf-8') as f:
        f.write(train_data)

    with open('data/test.txt', 'w', encoding='utf-8') as f:
        f.write(test_data)

    print("✅ Sample data files created successfully!")
    print(f"   - Training data: {len(train_data.split())} tokens")
    print(f"   - Test data: {len(test_data.split())} tokens")


if __name__ == "__main__":
    print("🚀 Setting up Legal NER DistilBERT Project...")
    create_directories()
    create_sample_data()
    print("\n✨ Setup complete! Run 'python main.py' to start.")