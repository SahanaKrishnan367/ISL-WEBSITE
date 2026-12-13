/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: { sans: ['Plus Jakarta Sans', 'ui-sans-serif', 'system-ui'] },
      colors: { ink: '#11252A', jade: '#0F766E', mint: '#DDF3E8', coral: '#F97360', sand: '#F4F1DE' },
      boxShadow: { kiosk: '0 16px 50px rgba(19, 52, 47, 0.10)' }
    },
  },
  plugins: [],
}
