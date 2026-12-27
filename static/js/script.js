
document.addEventListener("DOMContentLoaded", function () {

    async function loadIPLData() {

        try {
            const response = await fetch("/api/stats");
            const data = await response.json();

            if (data.error) {
                document.body.insertAdjacentHTML(
                    "beforeend",
                    `<p class="error">${data.error}</p>`
                );
                return;
            }

            // Dashboard statistics
            document.getElementById("matches").textContent =
                Number(data.matches).toLocaleString();

            document.getElementById("runs").textContent =
                Number(data.total_runs).toLocaleString();

            document.getElementById("wickets").textContent =
                Number(data.wickets).toLocaleString();

            document.getElementById("fours").textContent =
                Number(data.fours).toLocaleString();

            document.getElementById("sixes").textContent =
                Number(data.sixes).toLocaleString();

            document.getElementById("players").textContent =
                Number(data.players).toLocaleString();


            // Top 10 batsmen
            const batters = document.getElementById("batters");

            batters.innerHTML = `
                <div class="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>Rank</th>
                            <th>Player</th>
                            <th>Runs</th>
                            <th>Fours</th>
                            <th>Sixes</th>
                            <th>Strike Rate</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${data.top_batters.map((player, index) => `
                            <tr>
                                <td>${index + 1}</td>
                                <td>${escapeHTML(player.batter)}</td>
                                <td>${player.runs}</td>
                                <td>${player.fours}</td>
                                <td>${player.sixes}</td>
                                <td>${player.strike_rate}</td>
                            </tr>
                        `).join("")}
                    </tbody>
                </table>
                </div>
            `;


            // Top 10 bowlers
            const bowlers = document.getElementById("bowlers");

            bowlers.innerHTML = `
                <div class="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>Rank</th>
                            <th>Bowler</th>
                            <th>Wickets</th>
                            <th>Runs Conceded</th>
                            <th>Matches</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${data.top_bowlers.map((player, index) => `
                            <tr>
                                <td>${index + 1}</td>
                                <td>${escapeHTML(player.bowler)}</td>
                                <td>${player.wickets}</td>
                                <td>${player.runs_conceded}</td>
                                <td>${player.matches}</td>
                            </tr>
                        `).join("")}
                    </tbody>
                </table>
                </div>
            `;


            // Team performance
            const teams = document.getElementById("teams");

            teams.innerHTML = `
                <div class="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>Rank</th>
                            <th>Team</th>
                            <th>Total Runs</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${data.team_runs.map((team, index) => `
                            <tr>
                                <td>${index + 1}</td>
                                <td>${escapeHTML(team.team)}</td>
                                <td>${team.runs.toLocaleString()}</td>
                            </tr>
                        `).join("")}
                    </tbody>
                </table>
                </div>
            `;

        } catch (error) {
            console.error("IPL data loading error:", error);

            document.getElementById("batters").textContent =
                "Unable to load IPL data. Please check the Flask server.";
        }
    }


    // Prevent HTML injection when displaying dataset values
    function escapeHTML(value) {
        return String(value).replace(/[&<>"']/g, function (char) {
            return {
                "&": "&amp;",
                "<": "&lt;",
                ">": "&gt;",
                '"': "&quot;",
                "'": "&#039;"
            }[char];
        });
    }

    loadIPLData();

});
