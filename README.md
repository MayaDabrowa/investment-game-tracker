# Investment Game Tracker

A Streamlit website built from the "Investment Game Starter (Massive)" Colab notebook. It tracks the club's Stock Market Game portfolio with play money. Nothing in it is investment advice.

## What's on each page

| Page | What it shows |
|---|---|
| Portfolio | Value, gain since the start, cash left, how you compare with SPY, a chart against SPY, every holding with its gain or loss |
| Holdings | A form to add a trade, a table to fix or delete rows and record sales, game settings and the watchlist |
| Screener | The notebook's ranked watchlist, with sliders for the weights |
| Charts | Price with 50-day and 200-day averages, plus RSI, for any stock |
| Risk | A risk level and warning flags for each holding, volatility, and which stocks move together |
| Check a stock | Any ticker's risk level, warning flags and price vs SPY, how it moves with what you own, and what buying it would do to your cash and risk. Nothing is bought or saved |
| News | Latest headlines for your stocks with Massive's sentiment labels |

## Put it online (about 10 minutes)

### 1. Upload the files to GitHub
1. Unzip the download.
2. Open your repository on github.com and choose **Add file > Upload files**.
3. Drag in everything from the unzipped folder: `app.py`, `analytics.py`, `massive.py`, `portfolio.json`, `requirements.txt`, `README.md` and the `.streamlit` folder.
4. Press **Commit changes**.

The `.streamlit` folder only sets the blue accent color. If it won't upload, skip it. The app works without it.

### 2. Deploy on Streamlit
1. Go to share.streamlit.io and press **Create app**, then **Deploy a public app from GitHub**.
2. Pick your repository, branch `main`, and main file `app.py`.
3. Open **Advanced settings**. In the **Secrets** box, paste this line with your own key between the quotes:

   ```
   MASSIVE_API_KEY = "paste-your-key-here"
   ```
4. Press **Deploy**. The first build takes a few minutes.

Never put the key in a file on GitHub. Secrets are the only place it goes.

## Things to know

- **Prices are end-of-day.** Massive's free plan has no live prices. Each day's close shows up in the evening, and the app keeps prices for 3 hours before checking again. Use **Refresh prices** to check sooner.
- **The first load of the day is slow.** The free plan allows 5 downloads a minute. Six holdings take about a minute, and the Screener's watchlist takes about two more. After that, pages open right away.
- **Your total can differ a little from the game's.** The app subtracts a $5 fee per trade, but it doesn't know about interest on cash or dividends. Change the fee under Holdings > Game settings.
- **Sell-check prices** are optional. They're a price where you'd stop and reconsider a stock. The Risk page flags a holding that gets close to its price.

## Saving new holdings

Changes you make on the Holdings page last until you close the tab. To keep them, use one of these:

**Simple way.** Press **Download portfolio.json** in the app. On GitHub, open the repository, choose **Add file > Upload files**, drop the file in to replace the old one, and commit. The site updates in about a minute.

**Save button (optional setup).** This adds a **Save for everyone** button that updates GitHub for you.
1. On GitHub, open **Settings > Developer settings > Personal access tokens > Fine-grained tokens** and create a token. Give it access to **only this repository**, with **Contents: Read and write**.
2. In Streamlit, open your app's **Settings > Secrets** and add three lines:

   ```
   GITHUB_TOKEN = "paste-the-token-here"
   GITHUB_REPO = "your-username/your-repo-name"
   EDIT_PASSWORD = "a-password-you-choose"
   ```
3. Share the edit password only with teammates who should be able to change the portfolio. Anyone with the link can view the site, but saving needs the password.

## If something goes wrong

| What you see | What to do |
|---|---|
| "The Massive API key is missing" | Add `MASSIVE_API_KEY` in Streamlit's Secrets |
| "Massive didn't accept the API key" | Check the key was pasted correctly, inside the quotes |
| "No prices found for ..." | The ticker is misspelled or isn't covered. Fix it on the Holdings page |
| "requests-per-minute limit was hit" | Wait a minute and press Refresh prices |
| News says your plan doesn't include it | News isn't on your Massive plan. The other pages still work |

If you move to a paid Massive plan, add `REQUESTS_PER_MINUTE = 0` to Secrets to turn off the waiting.

## Files

- `app.py`: the pages
- `analytics.py`: the notebook's math (measures, the screen, the portfolio tracker, risk checks)
- `massive.py`: requests to Massive, with the 5-per-minute limit
- `portfolio.json`: your settings, watchlist and holdings
- `requirements.txt`: the Python packages Streamlit installs
