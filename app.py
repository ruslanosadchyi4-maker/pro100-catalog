from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
import re
import time
from typing import Any

from google import genai
from google.genai import types
import pandas as pd
from PIL import Image
import streamlit as st

st.set_page_config(
	page_title="PRO100 Catalog",
	page_icon="🛍️",
	layout="wide",
)

CSV_COLUMNS = [
	"ID",
	"Source File",
	"Title",
	"Category",
	"SKU",
	"Market Price",
	"Currency & Region",
	"Tags",
	"Description",
	"Settings",
]

REGIONS_CONFIG: dict[str, dict[str, str]] = {
	"Європа (ЄС / Іспанія)": {
		"market": "European Union / Spain",
		"currency": "EUR",
		"hint": "шукай ціни в євро (EUR) на європейських та іспанських ринках",
	},
	"США": {
		"market": "United States",
		"currency": "USD",
		"hint": "шукай ціни в доларах США (USD) на ринку США",
	},
	"Велика Британія": {
		"market": "United Kingdom",
		"currency": "GBP",
		"hint": "шукай ціни у фунтах стерлінгів (GBP) на ринку Великої Британії",
	},
	"Україна": {
		"market": "Ukraine",
		"currency": "UAH",
		"hint": "шукай ціни в гривнях (UAH) на українському ринку",
	},
}

if "catalog_items" not in st.session_state:
	st.session_state.catalog_items = []


def get_gemini_key() -> str:
	raw = st.secrets.get("GEMINI_API_KEY", "")
	return str(raw).strip() if raw else ""


def clean_cell(value: Any) -> str:
	if value is None:
		return ""
	if isinstance(value, list):
		text = ", ".join(str(x).strip() for x in value if str(x).strip())
	else:
		text = str(value)
	text = re.sub(r"[\r\n]+", " ", text)
	text = re.sub(r"\s{2,}", " ", text).strip()
	return text


def optimize_image_bytes(
	uploaded_file, max_side: int = 1400, quality: int = 85
) -> tuple[str, bytes]:
	uploaded_file.seek(0)
	img = Image.open(uploaded_file).convert("RGB")
	width, height = img.size
	longest_side = max(width, height)

	if longest_side > max_side:
		scale = max_side / longest_side
		new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
		img = img.resize(new_size, Image.Resampling.LANCZOS)

	buf = BytesIO()
	img.save(buf, format="JPEG", quality=quality, optimize=True)
	return uploaded_file.name, buf.getvalue()


def make_batches(items: list[Any], batch_size: int) -> list[list[Any]]:
	return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def parse_json_response(raw_text: str) -> list[dict[str, Any]]:
	cleaned = raw_text.strip()
	if cleaned.startswith("```"):
		cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
		cleaned = re.sub(r"\s*```$", "", cleaned)

	# Якщо модель додала пояснення до або після JSON-масиву, витягуємо масив
	match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
	if match:
		cleaned = match.group(0)

	parsed = json.loads(cleaned)
	if isinstance(parsed, dict):
		if "items" in parsed and isinstance(parsed["items"], list):
			return parsed["items"]
		return [parsed]
	if isinstance(parsed, list):
		return parsed
	return []


def analyze_photo_batch(
	client: genai.Client,
	batch_files: list[tuple[str, bytes]],
	target_language: str,
	tone_style: str,
	region_label: str,
	region_market: str,
	currency_code: str,
	region_hint: str,
	max_retries: int = 3,
) -> list[dict[str, Any]]:
	file_names = [name for name, _ in batch_files]
	contents: list[Any] = []

	for fname, img_bytes in batch_files:
		contents.append(f"Зображення з файлу: {fname}")
		contents.append(
			types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")
		)

	prompt = f"""
Ти — експерт з каталогізації товарів для e-commerce та Shopify.
Проаналізуй УСІ надані зображення ({', '.join(file_names)}) і знайди АКТУАЛЬНІ РИНКОВІ ЦІНИ через пошук для регіону: {region_market} ({region_label}).
Інструкція по регіону та валюті: {region_hint}. Валюта ціни: {currency_code}.

СУВОРІ ПРАВИЛА ДЛЯ ЦІН (НЕ ВИГАДУЙ):
- Шукай реальні актуальні ринкові ціни саме для регіону "{region_market}" у валюті "{currency_code}".
- ЗАБОРОНЕНО вигадувати ціни або ставити випадкові числа «на око», якщо товар не вдається впізнати або ціна не підтверджується пошуком/реальними аналогами.
- Якщо знайдено реальну ціну або діапазон — вкажи число або діапазон у {currency_code}, наприклад "49.00" або "45.00 - 65.00" (без зайвого тексту в полі ціни).
- Якщо достовірну ціну для цього регіону визначити неможливо — вкажи "Не визначено" (або "Not determined" англійською / "No determinado" іспанською, відповідно до мови опису).

ЗАГАЛЬНІ ВИМОГИ:
- Поверни JSON-масив об'єктів — по одному об'єкту на кожне зображення у вказаному порядку.
- Усі текстові значення (title, category, tags, description, market_price) мають бути мовою: {target_language}.
- Стиль опису: {tone_style}.

Поля кожного об'єкта:
- "source_file": точна назва файлу зі списку вище
- "title": коротка, чітка та приваблива назва товару (та модель/бренд, якщо впізнані)
- "category": основна категорія товару
- "sku": логічний артикул (наприклад, PRD-10482)
- "market_price": актуальна ціна або діапазон у {currency_code}, або "Не визначено"
- "tags": 3–5 ключових тегів через кому
- "description": чистий структурований опис товару в один абзац без переносів рядка
"""
	contents.append(prompt)

	last_error: Exception | None = None
	for attempt in range(1, max_retries + 1):
		try:
			response = client.models.generate_content(
				model="gemini-4.0-flash",
				contents=contents,
				config=types.GenerateContentConfig(
					tools=[types.Tool(google_search=types.GoogleSearch())],
					temperature=0.1,
				),
			)
			rows = parse_json_response(response.text or "[]")

			normalized_batch: list[dict[str, Any]] = []
			for idx, fname in enumerate(file_names):
				row = rows[idx] if idx < len(rows) and isinstance(rows[idx], dict) else {}
				normalized_batch.append({
					"Source File": clean_cell(row.get("source_file") or fname),
					"Title": clean_cell(row.get("title") or fname),
					"Category": clean_cell(row.get("category") or "General"),
					"SKU": clean_cell(row.get("sku") or f"PRD-{idx + 1:05d}"),
					"Market Price": clean_cell(
						row.get("market_price")
						or row.get("estimated_price")
						or "Не визначено"
					),
					"Currency & Region": f"{currency_code} ({region_label})",
					"Tags": clean_cell(row.get("tags") or ""),
					"Description": clean_cell(row.get("description") or ""),
					"Settings": f"{target_language} | {tone_style} | {region_label}",
				})
			return normalized_batch

		except Exception as exc:
			last_error = exc
			if attempt < max_retries:
				time.sleep(1.5 * attempt)

	return [
		{
			"Source File": clean_cell(fname),
			"Title": "Помилка обробки",
			"Category": "",
			"SKU": "",
			"Market Price": "Не визначено",
			"Currency & Region": f"{currency_code} ({region_label})",
			"Tags": "",
			"Description": clean_cell(f"Не вдалося обробити фото: {last_error}"),
			"Settings": f"{target_language} | {tone_style} | {region_label}",
		}
		for fname in file_names
	]


def build_catalog_dataframe(items: list[dict[str, Any]]) -> pd.DataFrame:
	if not items:
		return pd.DataFrame(columns=CSV_COLUMNS)

	prepared_rows = []
	for idx, item in enumerate(items, start=1):
		row = {"ID": idx}
		for col in CSV_COLUMNS:
			if col == "ID":
				continue
			row[col] = clean_cell(item.get(col, ""))
		prepared_rows.append(row)

	return pd.DataFrame(prepared_rows, columns=CSV_COLUMNS)


with st.sidebar:
	st.title("🛍️ PRO100 Catalog")
	st.markdown("### ⚙️ Налаштування генерації")

	target_language = st.selectbox(
		"Мова опису", ["Українська", "English", "Español"]
	)
	tone_style = st.selectbox(
		"Стиль комунікації",
		[
			"Комерційний (стандарт)",
			"Емоційний (для Instagram / TikTok)",
			"Технічний / B2B (для складу)",
		],
	)

	st.markdown("### 🌍 Регіон і валюта пошуку цін")
	region_choice = st.selectbox(
		"Регіон пошуку",
		list(REGIONS_CONFIG.keys()) + ["Інший регіон (вручну)"],
		index=0,
	)

	if region_choice == "Інший регіон (вручну)":
		custom_region = st.text_input(
			"Назва країни або регіону",
			placeholder="Наприклад: Канада або Німеччина",
		)
		custom_currency = st.text_input(
			"Код валюти",
			value="EUR",
			max_chars=10,
		)
		region_label = custom_region.strip() or "Custom Region"
		region_market = region_label
		currency_code = (custom_currency.strip().upper() or "EUR")
		region_hint = (
			f"шукай актуальні ціни у валюті {currency_code} на ринку {region_market}"
		)
	else:
		cfg = REGIONS_CONFIG[region_choice]
		region_label = region_choice
		region_market = cfg["market"]
		currency_code = cfg["currency"]
		region_hint = cfg["hint"]

	st.markdown("### ⚡ Швидкість і батчі")
	batch_size = st.slider(
		"Фото в одному запиті (батч)",
		min_value=1,
		max_value=6,
		value=3,
		help="Для пошуку цін через Google Search краще тримати батч 2–3 фото для вищої точності.",
	)
	max_workers = st.slider(
		"Паралельних потоків",
		min_value=1,
		max_value=4,
		value=2,
	)

	st.markdown("---")
	if st.button("🗑️ Очистити історію каталогу", use_container_width=True):
		st.session_state.catalog_items = []
		st.rerun()

	st.markdown("---")
	st.caption("🚀 Версія: 2.1.0 (Search + Region Selector)")

st.title("📦 Автоматизований каталог товарів")
st.markdown(
	"Завантажте **одне або одразу декілька зображень товарів** — ШІ проаналізує"
	" їх із пошуком актуальних цін у вибраному регіоні та сформує таблицю"
	" для експорту в CSV."
)
st.caption(f"Активний ринок пошуку цін: **{region_label}** · Валюта: **{currency_code}**")

api_key = get_gemini_key()
if not api_key:
	st.warning(
		"⚠️ Не знайдено `GEMINI_API_KEY` у Secrets. Додайте його в "
		"`.streamlit/secrets.toml` або в налаштуваннях Streamlit Cloud."
	)
	st.stop()

client = genai.Client(api_key=api_key)

uploaded_files = st.file_uploader(
	"Виберіть одне або кілька зображень товарів",
	type=["jpg", "jpeg", "png", "webp"],
	accept_multiple_files=True,
)

if uploaded_files:
	st.markdown(f"#### 🖼️ Обрано файлів: **{len(uploaded_files)}**")
	preview_cols = st.columns(min(len(uploaded_files), 5))
	for idx, f in enumerate(uploaded_files[:10]):
		with preview_cols[idx % len(preview_cols)]:
			st.image(f, caption=f.name, use_container_width=True)

	if st.button(
		f"🚀 Запустити аналіз і пошук цін ({len(uploaded_files)} фото)",
		type="primary",
	):
		start_time = time.time()
		progress_bar = st.progress(0)
		status_text = st.empty()

		try:
			status_text.info("Оптимізую зображення та формую батчі...")
			optimized_files = [optimize_image_bytes(f) for f in uploaded_files]
			batches = make_batches(optimized_files, batch_size=batch_size)

			batch_results: dict[int, list[dict[str, Any]]] = {}
			completed_batches = 0
			total_batches = len(batches)

			with ThreadPoolExecutor(
				max_workers=min(max_workers, total_batches)
			) as executor:
				future_to_idx = {
					executor.submit(
						analyze_photo_batch,
						client,
						batch,
						target_language,
						tone_style,
						region_label,
						region_market,
						currency_code,
						region_hint,
					): b_idx
					for b_idx, batch in enumerate(batches)
				}

				for future in as_completed(future_to_idx):
					b_idx = future_to_idx[future]
					batch_results[b_idx] = future.result()
					completed_batches += 1
					progress_bar.progress(completed_batches / total_batches)
					status_text.info(
						f"Оброблено батчів: {completed_batches} з {total_batches}..."
					)

			added_items: list[dict[str, Any]] = []
			for b_idx in range(total_batches):
				added_items.extend(batch_results.get(b_idx, []))

			st.session_state.catalog_items.extend(added_items)
			elapsed = time.time() - start_time

			status_text.empty()
			progress_bar.empty()
			st.success(
				f"✅ Готово! Оброблено {len(added_items)} товарів за {elapsed:.1f} сек."
			)

		except Exception as e:
			status_text.empty()
			progress_bar.empty()
			st.error(f"Сталася помилка під час пакетного аналізу: {e}")

if st.session_state.catalog_items:
	st.markdown("---")
	df_catalog = build_catalog_dataframe(st.session_state.catalog_items)
	csv_bytes = df_catalog.to_csv(index=False, encoding="utf-8-sig").encode(
		"utf-8-sig"
	)

	col_title, col_btn = st.columns([3, 1])
	with col_title:
		st.markdown(f"### 📚 Таблиця каталогу ({len(df_catalog)} позицій)")
	with col_btn:
		st.download_button(
			label="📥 Завантажити чистий CSV",
			data=csv_bytes,
			file_name="pro100_catalog_clean.csv",
			mime="text/csv",
			type="secondary",
			use_container_width=True,
		)

	st.dataframe(df_catalog, use_container_width=True, hide_index=True)
