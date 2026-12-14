def get_split(subject):
    """
    Return the patient-independent CHB-MIT split.

    subject: integer from 1 to 24.
    """

    # chb01 and chb21 belong to the same patient
    if subject == 21:
        subject = 1

    if 1 <= subject <= 19:
        return "train"

    if subject in (20, 22):
        return "val"

    if subject in (23, 24):
        return "test"

    raise ValueError(f"Unknown CHB-MIT subject: {subject}")


if __name__ == "__main__":
    for subject in range(1, 25):
        print(f"chb{subject:02d}: {get_split(subject)}")

    assert get_split(1) == get_split(21)
    assert get_split(20) == "val"
    assert get_split(23) == "test"

    print("\nPASS: CHB-MIT patient splits verified.")
