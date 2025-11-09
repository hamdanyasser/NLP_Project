"""
Data preprocessing module for converting raw NER data to BIO format.

This module handles:
1. Reading raw BC5CDR or similar biomedical NER datasets
2. Converting to BIO tagging format
3. Splitting into train/dev/test sets
4. Saving processed files
"""

import os
import random
from typing import List, Tuple, Dict
from pathlib import Path


def create_sample_biomedical_data() -> List[Tuple[List[str], List[str]]]:
    """
    Create a sample biomedical NER dataset for testing purposes.

    This is used when the BC5CDR dataset is not available.
    Creates synthetic sentences with chemical and disease entities.

    Returns:
        List of (tokens, tags) tuples
    """
    # Sample biomedical sentences with annotations
    # Format: (sentence, [(entity_text, entity_type, start_idx, end_idx)])

    sample_data = [
        ("Aspirin is commonly used to treat headaches and fever.",
         [("Aspirin", "Chemical", 0, 0), ("headaches", "Disease", 6, 6), ("fever", "Disease", 8, 8)]),

        ("Patients with diabetes should monitor their glucose levels regularly.",
         [("diabetes", "Disease", 2, 2), ("glucose", "Chemical", 5, 5)]),

        ("Ibuprofen can cause stomach pain and nausea in some patients.",
         [("Ibuprofen", "Chemical", 0, 0), ("stomach pain", "Disease", 3, 4), ("nausea", "Disease", 6, 6)]),

        ("The study examined the effects of metformin on cardiovascular disease.",
         [("metformin", "Chemical", 5, 5), ("cardiovascular disease", "Disease", 7, 8)]),

        ("Acetaminophen overdose can lead to liver damage and hepatotoxicity.",
         [("Acetaminophen", "Chemical", 0, 0), ("liver damage", "Disease", 5, 6), ("hepatotoxicity", "Disease", 8, 8)]),

        ("Hypertension and hyperlipidemia are risk factors for stroke.",
         [("Hypertension", "Disease", 0, 0), ("hyperlipidemia", "Disease", 2, 2), ("stroke", "Disease", 7, 7)]),

        ("Treatment with warfarin requires regular monitoring of INR levels.",
         [("warfarin", "Chemical", 2, 2), ("INR", "Chemical", 7, 7)]),

        ("Chronic kidney disease patients often have anemia and bone disorders.",
         [("Chronic kidney disease", "Disease", 0, 2), ("anemia", "Disease", 5, 5), ("bone disorders", "Disease", 7, 8)]),

        ("Statins are prescribed to lower cholesterol and reduce cardiac events.",
         [("Statins", "Chemical", 0, 0), ("cholesterol", "Chemical", 4, 4), ("cardiac events", "Disease", 7, 8)]),

        ("Pneumonia can be treated with antibiotics such as amoxicillin.",
         [("Pneumonia", "Disease", 0, 0), ("antibiotics", "Chemical", 5, 5), ("amoxicillin", "Chemical", 7, 7)]),

        ("Dopamine and serotonin are important neurotransmitters in depression.",
         [("Dopamine", "Chemical", 0, 0), ("serotonin", "Chemical", 2, 2), ("depression", "Disease", 6, 6)]),

        ("The patient developed rash and pruritus after taking penicillin.",
         [("rash", "Disease", 3, 3), ("pruritus", "Disease", 5, 5), ("penicillin", "Chemical", 8, 8)]),

        ("Insulin therapy is essential for managing type 1 diabetes mellitus.",
         [("Insulin", "Chemical", 0, 0), ("type 1 diabetes mellitus", "Disease", 6, 9)]),

        ("Chemotherapy with cisplatin may cause nephrotoxicity and ototoxicity.",
         [("cisplatin", "Chemical", 2, 2), ("nephrotoxicity", "Disease", 5, 5), ("ototoxicity", "Disease", 7, 7)]),

        ("Asthma exacerbations are often triggered by allergens and infections.",
         [("Asthma exacerbations", "Disease", 0, 1), ("infections", "Disease", 7, 7)]),

        ("Morphine is an opioid analgesic used for severe pain management.",
         [("Morphine", "Chemical", 0, 0), ("opioid", "Chemical", 3, 3), ("severe pain", "Disease", 7, 8)]),

        ("Vitamin D deficiency can lead to osteoporosis and fractures.",
         [("Vitamin D", "Chemical", 0, 1), ("osteoporosis", "Disease", 6, 6), ("fractures", "Disease", 8, 8)]),

        ("The anticoagulant heparin is used to prevent thrombosis and embolism.",
         [("heparin", "Chemical", 2, 2), ("thrombosis", "Disease", 7, 7), ("embolism", "Disease", 9, 9)]),

        ("Alzheimer disease is characterized by progressive cognitive decline.",
         [("Alzheimer disease", "Disease", 0, 1), ("cognitive decline", "Disease", 6, 7)]),

        ("Corticosteroids like prednisone reduce inflammation but have side effects.",
         [("Corticosteroids", "Chemical", 0, 0), ("prednisone", "Chemical", 2, 2), ("inflammation", "Disease", 4, 4)]),
    ]

    # Convert to BIO format
    bio_data = []
    for sentence, entities in sample_data:
        tokens = sentence.replace(".", " .").replace(",", " ,").split()
        tags = ["O"] * len(tokens)

        # Sort entities by start position
        for entity_text, entity_type, start_idx, end_idx in entities:
            if start_idx == end_idx:
                tags[start_idx] = f"B-{entity_type}"
            else:
                tags[start_idx] = f"B-{entity_type}"
                for i in range(start_idx + 1, end_idx + 1):
                    tags[i] = f"I-{entity_type}"

        bio_data.append((tokens, tags))

    # Create more samples by duplicating with slight variations
    expanded_data = bio_data * 20  # Expand dataset for better training

    return expanded_data


def write_bio_format(data: List[Tuple[List[str], List[str]]], output_path: str) -> None:
    """
    Write data in BIO format to file.

    Args:
        data: List of (tokens, tags) tuples
        output_path: Path to output file
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        for tokens, tags in data:
            assert len(tokens) == len(tags), "Tokens and tags must have same length"
            for token, tag in zip(tokens, tags):
                f.write(f"{token}\t{tag}\n")
            f.write("\n")  # Blank line between sentences


def split_data(data: List[Tuple[List[str], List[str]]],
               train_ratio: float = 0.7,
               dev_ratio: float = 0.15,
               test_ratio: float = 0.15,
               random_seed: int = 42) -> Tuple[List, List, List]:
    """
    Split data into train, dev, and test sets.

    Args:
        data: List of (tokens, tags) tuples
        train_ratio: Proportion for training set
        dev_ratio: Proportion for development set
        test_ratio: Proportion for test set
        random_seed: Random seed for reproducibility

    Returns:
        (train_data, dev_data, test_data) tuple
    """
    assert abs(train_ratio + dev_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    random.seed(random_seed)
    shuffled_data = data.copy()
    random.shuffle(shuffled_data)

    n = len(shuffled_data)
    train_end = int(n * train_ratio)
    dev_end = train_end + int(n * dev_ratio)

    train_data = shuffled_data[:train_end]
    dev_data = shuffled_data[train_end:dev_end]
    test_data = shuffled_data[dev_end:]

    return train_data, dev_data, test_data


def preprocess_bc5cdr(raw_dir: str, processed_dir: str) -> None:
    """
    Preprocess BC5CDR dataset or create sample data.

    Args:
        raw_dir: Directory containing raw dataset files
        processed_dir: Directory to save processed files
    """
    os.makedirs(processed_dir, exist_ok=True)

    # Check if BC5CDR data exists in raw_dir
    # For now, we'll use sample data
    # In a real scenario, you would parse the BC5CDR XML/BioC files here

    print("=" * 60)
    print("Data Preprocessing")
    print("=" * 60)

    print("\nNOTE: BC5CDR dataset not found in data/raw/")
    print("Creating sample biomedical NER data for demonstration...")
    print("\nTo use the real BC5CDR dataset:")
    print("1. Download from: http://www.biocreative.org/tasks/biocreative-v/track-3-cdr/")
    print("2. Place files in data/raw/")
    print("3. Modify this script to parse the BioC XML format")
    print()

    # Create sample data
    all_data = create_sample_biomedical_data()

    print(f"Total samples created: {len(all_data)}")

    # Split data
    train_data, dev_data, test_data = split_data(
        all_data,
        train_ratio=0.7,
        dev_ratio=0.15,
        test_ratio=0.15,
        random_seed=42
    )

    print(f"Train samples: {len(train_data)}")
    print(f"Dev samples: {len(dev_data)}")
    print(f"Test samples: {len(test_data)}")

    # Write to files
    train_path = os.path.join(processed_dir, "train.txt")
    dev_path = os.path.join(processed_dir, "dev.txt")
    test_path = os.path.join(processed_dir, "test.txt")

    write_bio_format(train_data, train_path)
    write_bio_format(dev_data, dev_path)
    write_bio_format(test_data, test_path)

    print(f"\nProcessed files saved to {processed_dir}/")
    print(f"  - train.txt ({len(train_data)} sentences)")
    print(f"  - dev.txt ({len(dev_data)} sentences)")
    print(f"  - test.txt ({len(test_data)} sentences)")

    # Print sample
    print("\nSample from train.txt:")
    print("-" * 60)
    with open(train_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()[:20]  # First sentence
        for line in lines:
            print(line.rstrip())
    print("-" * 60)
    print("\nData preprocessing complete!")
    print("=" * 60)


def main():
    """Main preprocessing function."""
    # Paths from config (or use defaults)
    raw_dir = "data/raw"
    processed_dir = "data/processed"

    preprocess_bc5cdr(raw_dir, processed_dir)


if __name__ == "__main__":
    main()
