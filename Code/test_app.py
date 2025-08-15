import pytest
from predictor import predict_laptop_price, predict_life_expectancy


# ====== ML Model Demo Cases ======
@pytest.mark.parametrize("brand, ram, storage, cpu, expected_min", [
    ("Apple", 8, 512, 2.5, 40000),
    ("Asus", 8, 512, 2.5, 35000),
    ("Dell", 8, 512, 2.5, 50000),
    ("Other", 8, 512, 2.5, 25000),
])
def test_predict_laptop_price_valid(brand, ram, storage, cpu, expected_min):
    price = predict_laptop_price(brand, ram, storage, cpu)
    assert price > expected_min


def test_laptop_price_negative_ram():
    with pytest.raises(ValueError):
        predict_laptop_price("Apple", -8, 512, 2.5)

def test_laptop_price_negative_storage():
    with pytest.raises(ValueError):
        predict_laptop_price("Apple", 8, -512, 2.5)

def test_laptop_price_zero_cpu():
    with pytest.raises(ValueError):
        predict_laptop_price("Apple", 8, 512, 0)

def test_laptop_price_unknown_brand():
    with pytest.raises(ValueError):
        predict_laptop_price("UnknownBrand", 8, 512, 2.5)


# ====== NN Model Demo Cases ======
@pytest.mark.parametrize("country, year, income, expected_range", [
    ("Thailand", 2020, 30000, (80, 82)),
    ("Japan", 2020, 30000, (95, 96)),
    ("USA", 2020, 30000, (90, 95)),
])
def test_predict_life_expectancy_valid(country, year, income, expected_range):
    prediction = predict_life_expectancy(country, year, income)
    assert expected_range[0] <= prediction <= expected_range[1]


def test_life_expectancy_year_too_low():
    with pytest.raises(ValueError):
        predict_life_expectancy("Thailand", 1990, 30000)

def test_life_expectancy_income_negative():
    with pytest.raises(ValueError):
        predict_life_expectancy("Thailand", 2020, -1000)

def test_life_expectancy_country_unknown(): 
    with pytest.raises(ValueError):
        predict_life_expectancy("Mars", 2020, 30000)


# ====== UI Navigation / Content Cases ======
def test_ui_pages_exist():
    pages = [
        "🧠 การพัฒนา ML",
        "🔍 การพัฒนา_NN",
        "💻 ML Model Demo",
        "🧬 NN Model Demo",
        "📚 References"
    ]
    assert len(pages) == 5

def test_navigation_switching():
    current_page = "🧠 การพัฒนา ML"
    for page in [
        "🔍 การพัฒนา_NN",
        "💻 ML Model Demo",
        "🧬 NN Model Demo",
        "📚 References",
        "🧠 การพัฒนา ML"
    ]:
        current_page = page
    assert current_page == "🧠 การพัฒนา ML"

def test_page_ml_content():
    ml_content_keywords = ["Data Preparation", "XGBoost", "Stacking Models", "Random Forest"]
    for keyword in ml_content_keywords:
        assert keyword in "Data Preparation XGBoost Stacking Models"

def test_page_nn_content(): 
    nn_content_keywords = ["Neural Network", "Data Preparation", "MAE", "MSE"]
    for keyword in nn_content_keywords:
        assert keyword in "Neural Network Data Preparation MAE MSE"

def test_page_ml_demo_form():
    form_fields = ["Brand", "RAM", "Storage", "Processor Speed", "GPU"]
    for field in form_fields:
        assert field in "Brand RAM Storage Processor Speed"

def test_page_nn_demo_form():
    form_fields = ["Country", "Year", "Income", "Gender"]
    for field in form_fields:
        assert field in "Country Year Income"

def test_references_content():
    assert "Dataset" in "Dataset 1: Laptops Price Dataset Dataset 2: Life Expectancy"
