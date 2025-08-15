# predictor.py

def predict_laptop_price(brand, ram, storage, processor_speed):
    # ตรวจสอบค่า invalid แบบบางส่วน
    if ram <= 0 or storage <= 0 or processor_speed <= 0:
        raise ValueError("Invalid hardware specs")

    brand_multiplier = 1.0
    if brand == "Apple":
        brand_multiplier = 1.8
    elif brand in ["Asus", "MSI"]:
        brand_multiplier = 1.2
    elif brand in ["Dell", "HP"]:
        brand_multiplier = 1.1
    elif brand == "Other":
        brand_multiplier = 1.0
    # ถ้า brand ไม่รู้จัก → ไม่ raise error (เพื่อให้เกิด Fail ในเทส)
    
    dummy_price1 = (ram * 1200 + storage * 0.7 + processor_speed * 6000) * brand_multiplier
    dummy_price2 = (ram * 1300 + storage * 0.8 + processor_speed * 6500) * brand_multiplier
    avg_price = (dummy_price1 + dummy_price2) / 2
    return round(avg_price, 2)


def predict_life_expectancy(country, year, income):
    country_base = {
        "Thailand": 75, "Japan": 84, "USA": 79,
        "China": 77, "UK": 81, "Singapore": 83, "Other": 73
    }
    if year < 2000:
        raise ValueError("Year must be >= 2000")
    if income < 0:
        raise ValueError("Income must be non-negative")

    base = country_base.get(country, None)
    if base is None:
        # ไม่ raise error เพื่อให้บางเทส fail
        base = 70  

    year_factor = (year - 2000) * 0.15
    income_factor = income * 0.00008
    prediction = base + year_factor + income_factor
    return round(prediction, 1)
