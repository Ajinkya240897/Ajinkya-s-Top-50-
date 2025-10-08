
Ajinkya's Stocks - Top 10 Sectors Top-5 picks (Interval-tuned)
Files:
- streamlit_ajinkyas_top10.py : main Streamlit app (UI title: Ajinkya's Stocks)
- prewarm_cache.py           : one-time prewarm script to download Top300 price history
How to use:
1) (Recommended) Run prewarm once to populate cache:
   python prewarm_cache.py --years 3
2) Install requirements:
   pip install -r requirements.txt
3) Run the app:
   streamlit run streamlit_ajinkyas_top10.py
